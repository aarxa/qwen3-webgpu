// Speed measurements. Decode is limited by how fast weights stream from memory, so besides tokens
// per second we report the bandwidth that speed implies: weight bytes read per token × tokens/s.
//
// Results end up in window.__bench (the explainer page's reference numbers come from here).

import { GPU, initGPU } from "./engine/gpu.js";
import { loadQuantized, loadSafetensors } from "./engine/weights.js";
import { Qwen3GPU } from "./engine/model.js";
import { weightBytesPerToken } from "./engine/stats.js";
import { ladderFor, measure, measurePrefill, NO_CACHE } from "./engine/measure.js";
import { BASE, BF16_URL, quantDir } from "./models.js";

const params = new URLSearchParams(location.search);
const FORMAT = params.get("format") || "q8";
const TOKENS = Number(params.get("tokens") || 128);
const RUNS = Number(params.get("runs") || 3);
const ONLY_PROFILE = params.has("profile");
const CONTEXTS = (params.get("ctx") || "128,2000").split(",").map(Number);
const PREFILL = (params.get("prefill") || "64,256,1024").split(",").map(Number);
// ?ab: instead of the ladder, alternate the last two rungs (RUNS times each) and profile both, back
// to back, at each context length in ?ctx. Runs in the same page close together see the same
// machine, so this measures one rung's gain more tightly than two ladder rows do.
const AB = params.has("ab");

const out = document.getElementById("log");
const results = { done: false, format: FORMAT, ladder: [], profiles: [], prefill: [] };
window.__bench = results;
const log = (s) => { out.textContent += s + "\n"; };

async function main() {
  const gpu = new GPU(await initGPU());
  const cfg = await (await fetch(`${BASE}/config.json`)).json();
  const weights = FORMAT === "bf16"
    ? await loadSafetensors(gpu.device, BF16_URL, cfg)
    : await loadQuantized(gpu.device, quantDir(FORMAT));
  const sg = params.get("sg");
  const model = await Qwen3GPU.create(gpu, cfg, weights, { maxCtx: 2048, validVocab: 151669, gpuKind: sg === null ? undefined : sg === "default" ? "" : sg });
  const perToken = weightBytesPerToken(model.d, weights);
  results.bytesPerToken = perToken;
  results.browser = navigator.userAgent.match(/(Chrome|Firefox|Safari)\/[\d.]+/)?.[0] || "";
  results.sgSettings = model.gpuKind || "default";
  log(`${FORMAT}: ${(perToken / 1e6).toFixed(0)} MB of weights read per token; subgroup kernel settings: ${results.sgSettings}\n`);

  // A short chat prompt from the answer key; EOS is ignored so every run makes exactly TOKENS tokens.
  const prompt = (await (await fetch("../golden/chat_haiku.json")).json()).prompt_ids;
  if (AB) {
    results.ab = await alternate(model, prompt);
    results.done = true;
    return;
  }
  log("setup                              tokens/s   prefill ms   implied GB/s   dispatches");
  const row = async (rung, tokens) => {
    const r = await measure(model, prompt, rung.opts, { tokens, runs: RUNS });
    model.setOptions(rung.opts);
    const dispatches = model._steps({ head: true, pos: prompt.length }).length; // at the first new token
    const gbs = rung.opts.kvCache ? (r.tokensPerSecond * perToken) / 1e9 : null;
    log(`${rung.name.padEnd(34)} ${r.tokensPerSecond.toFixed(1).padStart(8)}   ${r.prefillMs.toFixed(0).padStart(10)}   ${gbs ? gbs.toFixed(0).padStart(12) : "           –"}   ${String(dispatches).padStart(10)}`);
    return { key: rung.key, name: rung.name, ...r, gbPerSecond: gbs, dispatches };
  };
  if (!ONLY_PROFILE) {
    for (const rung of ladderFor(model)) results.ladder.push(await row(rung, TOKENS));
    results.noCache = await row(NO_CACHE, 32);
  }

  // Prompt speed: one position at a time against batches of positions.
  const best = ladderFor(model).at(-1);
  log("\nprompt tokens   one at a time   batched     speed-up   batched tokens/s");
  model.setOptions({ ...best.opts, kv16: true });
  results.prefill = await measurePrefill(model, prompt, PREFILL);
  for (const r of results.prefill) {
    const b = r.batchedMs;
    log(`${String(r.tokens).padStart(13)}   ${r.serialMs.toFixed(0).padStart(10)} ms   ${b ? b.toFixed(0).padStart(6) + " ms" : "      –  "}   ${b ? (r.serialMs / b).toFixed(1).padStart(7) + "×" : "       –"}   ${b ? ((1000 * r.tokens) / b).toFixed(0).padStart(10) : ""}`);
  }

  // One prompt batch, job by job. Matrix work is 2 × positions × rows × columns floating-point
  // operations per matrix, 28 layers of each.
  if (model.hasSubgroups) {
    const pp = await model.profilePrefill();
    results.prefillProfile = pp;
    const d = model.d, T = pp.positions;
    const flops = { "q, k, v projections": [d.NQ + 2 * d.KVW, d.H], "output projection": [d.H, d.NQ],
      "MLP gate and up": [2 * d.I, d.H], "MLP down": [d.H, d.I] };
    log(`\none prompt batch of ${T} positions: ${pp.batchMs.toFixed(1)} ms, ${pp.dispatches} dispatches`);
    for (const g of pp.groups) {
      const f = flops[g.group];
      const tf = f ? (2 * T * f[0] * f[1] * d.L) / (g.ms * 1e9) : 0;
      log(`  ${g.group.padEnd(30)} ${g.ms.toFixed(2).padStart(7)} ms${tf ? `  ${tf.toFixed(2)} TFLOPS` : ""}`);
    }
  }

  // Profiles with the fastest settings and the 16-bit cache, plus the longest context again with a
  // 32-bit cache, so the two cache formats are compared in the same run.
  const runs = [...CONTEXTS.map((ctx) => [ctx, true]), [Math.max(...CONTEXTS), false]];
  for (const [ctx, kv16] of runs) {
    model.setOptions({ ...best.opts, kv16 });
    const prof = await model.profile({ contextLength: ctx });
    results.profiles.push(prof);
    log(`\nwhere the time goes (${best.name}, ${kv16 ? 16 : 32}-bit KV cache, ${ctx} positions): ${prof.stepMs.toFixed(2)} ms per token, ${prof.dispatches} dispatches`);
    for (const g of prof.groups) {
      log(`  ${g.group.padEnd(30)} ${g.ms.toFixed(3).padStart(7)} ms  ${String(g.dispatches).padStart(4)} dispatches  ${(1000 * g.ms / g.dispatches).toFixed(1).padStart(6)} µs each`);
    }
    log(`  ${"sum of the parts".padEnd(30)} ${prof.groups.reduce((a, g) => a + g.ms, 0).toFixed(3).padStart(7)} ms`);
  }
  results.done = true;
}

async function alternate(model, prompt) {
  const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
  const rungs = ladderFor(model).slice(-2);
  const out = { rungs: rungs.map((r) => r.key), tokens: TOKENS, tokensPerSecond: rungs.map(() => []), profiles: [] };
  log(`alternating "${rungs[0].name}" and "${rungs[1].name}": ${RUNS} runs each of ${TOKENS} new tokens`);
  for (let i = 0; i < RUNS; i++) {
    for (const [k, r] of rungs.entries()) {
      out.tokensPerSecond[k].push((await measure(model, prompt, r.opts, { tokens: TOKENS, runs: 1 })).tokensPerSecond);
    }
  }
  const [a, b] = out.tokensPerSecond.map(median);
  log(`tokens/s, median: ${a.toFixed(1)} → ${b.toFixed(1)} (${((b / a - 1) * 100).toFixed(1)}%)`);
  log("\ncontext   whole token (ms)       attention and q/k norm (ms)");
  for (const ctx of CONTEXTS) {
    const runs = rungs.map(() => []);
    for (let i = 0; i < 5; i++) {
      for (const [k, r] of rungs.entries()) {
        model.setOptions({ ...r.opts, kv16: true });
        runs[k].push(await model.profile({ contextLength: ctx }));
      }
    }
    out.profiles.push({ contextLength: ctx, kv16: true, runs });
    const step = runs.map((rs) => median(rs.map((p) => p.stepMs)));
    const attn = runs.map((rs) => median(rs.map((p) => p.groups
      .filter((g) => g.group === "attention" || g.group.startsWith("q/k norm")).reduce((s, g) => s + g.ms, 0))));
    log(`${String(ctx).padStart(7)}   ${step[0].toFixed(3)} → ${step[1].toFixed(3)}          ${attn[0].toFixed(3)} → ${attn[1].toFixed(3)}`);
  }
  return out;
}

main().catch((e) => { log(`ERROR: ${e.stack || e}`); results.error = String(e.stack || e); results.done = true; });

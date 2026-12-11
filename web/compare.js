// This engine and WebLLM on the same test, in one page: same GPU, prompt, greedy decoding, token
// count and timer. The timer is ours for both engines: performance.now() when each new token reaches
// the page, and tokens/s = (tokens − 1) ÷ (last token − first token). Each engine's own readout is
// kept next to it as a cross-check.
//
// Results end up in window.__compare.

import * as webllm from "https://esm.run/@mlc-ai/web-llm@0.2.89";
import { GPU, initGPU } from "./engine/gpu.js";
import { loadQuantized, loadSafetensors } from "./engine/weights.js";
import { Qwen3GPU } from "./engine/model.js";
import { weightBytesPerToken } from "./engine/stats.js";
import { ladderFor } from "./engine/measure.js";
import { Tokenizer } from "./engine/tokenizer.js";

const WEBLLM_VERSION = "0.2.89";
const MODEL = "/models/Qwen3-0.6B";
const PAIRS = {
  q4: { ours: "4-bit weights, 8-bit output table", webllm: "Qwen3-0.6B-q4f16_1-MLC" },
  bf16: { ours: "16-bit (bfloat16, the original weights)", webllm: "Qwen3-0.6B-q0f16-MLC" },
};
const params = new URLSearchParams(location.search);
const FORMAT = params.get("format") || "q4";
const RUNS = Number(params.get("runs") || 5);
const TOKENS = Number(params.get("tokens") || 128);
const WEBLLM_MODEL = params.get("webllm") || PAIRS[FORMAT].webllm;
const PROMPT = "Write a haiku about GPUs.";

// ?trace: no timed runs; instead one run of each engine with WebGPU calls counted, to see how each
// spends a token: GPU jobs (dispatches), submissions, reads back to the page, and the time between
// an answer reaching the page and the next GPU work being sent. Wrapping the calls costs a little,
// so traced runs aren't used for speed.
const TRACE = params.has("trace");
const T = { on: false };
const resetTrace = () => Object.assign(T, { devices: T.devices || [], submits: [], answers: [], dispatches: 0, passes: 0, reads: 0, readBytes: 0, writes: 0 });
if (TRACE) {
  resetTrace();
  const wrap = (proto, name, fn) => { const orig = proto[name]; proto[name] = function (...a) { return fn.call(this, orig, a); }; };
  T.devices = [];
  wrap(GPUAdapter.prototype, "requestDevice", function (orig, a) { T.devices.push([...(a[0]?.requiredFeatures || [])]); return orig.apply(this, a); });
  wrap(GPUQueue.prototype, "submit", function (orig, a) { if (T.on) T.submits.push(performance.now()); return orig.apply(this, a); });
  for (const n of ["dispatchWorkgroups", "dispatchWorkgroupsIndirect"]) {
    wrap(GPUComputePassEncoder.prototype, n, function (orig, a) { if (T.on) T.dispatches++; return orig.apply(this, a); });
  }
  // With T.split on, a compute pass is opened and closed around every GPU job, the way WebLLM's
  // runtime encodes them, instead of one pass holding many jobs: to measure what a pass costs.
  wrap(GPUCommandEncoder.prototype, "beginComputePass", function (orig, a) {
    if (!T.split) { if (T.on) T.passes++; return orig.apply(this, a); }
    const enc = this, groups = [];
    let pipe;
    const run = (f) => {
      const p = orig.call(enc);
      if (T.on) T.passes++;
      p.setPipeline(pipe);
      groups.forEach((g, i) => g && p.setBindGroup(i, g));
      f(p);
      p.end();
    };
    return {
      setPipeline: (x) => { pipe = x; },
      setBindGroup: (i, g) => { groups[i] = g; },
      dispatchWorkgroups: (...d) => run((p) => p.dispatchWorkgroups(...d)),
      dispatchWorkgroupsIndirect: (...d) => run((p) => p.dispatchWorkgroupsIndirect(...d)),
      end: () => {},
    };
  });
  wrap(GPUQueue.prototype, "writeBuffer", function (orig, a) { if (T.on) T.writes++; return orig.apply(this, a); });
  wrap(GPUBuffer.prototype, "mapAsync", function (orig, a) {
    const p = orig.apply(this, a);
    if (T.on) { T.reads++; T.readBytes += a[2] ?? this.size - (a[1] ?? 0); p.then(() => T.answers.push(performance.now()), () => {}); }
    return p;
  });
  wrap(GPUQueue.prototype, "onSubmittedWorkDone", function (orig, a) {
    const p = orig.apply(this, a);
    if (T.on) { T.reads++; p.then(() => T.answers.push(performance.now()), () => {}); }
    return p;
  });
}
function traceSummary(tokens) {
  // For each answer that reached the page, the time until the next submission: if the engine
  // queues nothing ahead, the GPU has no work during it.
  const subs = [...T.submits].sort((a, b) => a - b);
  let gap = 0, gaps = 0;
  for (const t of [...T.answers].sort((a, b) => a - b)) {
    const next = subs.find((s) => s > t);
    if (next !== undefined) { gap += next - t; gaps++; }
  }
  // Between two answers: how long the page takes to send the next token's work (answer → last
  // submission), and how long the GPU still runs after that (last submission → next answer). If the
  // second is small, the GPU is mostly waiting on the page.
  const ans = [...T.answers].sort((a, b) => a - b);
  let sending = 0, tail = 0, cycles = 0;
  for (let i = 0; i + 1 < ans.length; i++) {
    const inside = subs.filter((s) => s > ans[i] && s < ans[i + 1]);
    if (!inside.length) continue;
    sending += inside.at(-1) - ans[i];
    tail += ans[i + 1] - inside.at(-1);
    cycles++;
  }
  return {
    msSendingPerCycle: cycles ? sending / cycles : null, msGpuAfterLastSubmitPerCycle: cycles ? tail / cycles : null, cycles,
    dispatchesPerToken: T.dispatches / tokens, passesPerToken: T.passes / tokens, submitsPerToken: T.submits.length / tokens,
    readsPerToken: T.reads / tokens, bytesReadPerToken: T.readBytes / tokens, writesPerToken: T.writes / tokens,
    msFromAnswerToNextSubmitPerToken: gap / tokens, answersFollowedBySubmit: gaps,
  };
}

const out = document.getElementById("log");
const log = (s) => { out.textContent += s + "\n"; };
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
const R = { done: false, date: new Date().toISOString().slice(0, 10), format: FORMAT, prompt: PROMPT, tokens: TOKENS, runs: RUNS };
window.__compare = R;

// Time a stream of new tokens. `each` returns how many tokens an item carries (0 for items that
// carry none, such as WebLLM's final usage chunk).
async function timeStream(iter, each) {
  const t0 = performance.now();
  let first = 0, last = 0, n = 0;
  for await (const item of iter) {
    const k = each(item);
    if (!k) continue;
    const now = performance.now();
    if (!first) first = now;
    last = now;
    n += k;
  }
  return { tokens: n, firstTokenMs: first - t0, tokensPerSecond: ((n - 1) * 1000) / (last - first) };
}

async function main() {
  if (document.visibilityState !== "visible") log("WARNING: this tab is in the background; timings may be throttled.");

  // ---- this engine
  const gpu = new GPU(await initGPU());
  const cfg = await (await fetch(`${MODEL}/config.json`)).json();
  const tok = await Tokenizer.fromUrl(`${MODEL}/tokenizer.json`);
  const weights = FORMAT === "bf16"
    ? await loadSafetensors(gpu.device, `${MODEL}/model.safetensors`, cfg)
    : await loadQuantized(gpu.device, `${MODEL}-${FORMAT}`);
  const model = await Qwen3GPU.create(gpu, cfg, weights, { maxCtx: 2048, validVocab: tok.vocabSize });
  const best = ladderFor(model).at(-1);
  model.setOptions({ ...best.opts, kv16: true });
  const golden = await (await fetch("/golden/chat_haiku.json")).json();
  const promptIds = golden.prompt_ids, promptText = golden.prompt;
  R.browser = navigator.userAgent.match(/(Chrome|Firefox|Safari)\/[\d.]+/)?.[0] || navigator.userAgent;
  R.gpu = [gpu.info?.vendor, gpu.info?.architecture, gpu.info?.description].filter(Boolean).join(" ");
  R.thisEngine = {
    weights: PAIRS[FORMAT].ours, settings: `${best.name}, fused, queued, 16-bit KV cache`,
    promptTokens: promptIds.length, weightBytesPerToken: weightBytesPerToken(model.d, weights), runs: [],
  };
  log(`this engine: ${PAIRS[FORMAT].ours}, ${(R.thisEngine.weightBytesPerToken / 1e6).toFixed(0)} MB read per token, prompt ${promptIds.length} tokens`);

  const ours = async (n) => {
    const ids = [];
    let internal = 0;
    const r = await timeStream(
      (async function* () {
        for await (const t of model.generate(promptIds, { maxNewTokens: n, stopIds: [] })) { ids.push(t.id); internal = t.tokensPerSecond; yield t; }
      })(),
      () => 1,
    );
    return { ...r, ownReadout: internal, text: tok.decode(ids, { skipSpecialTokens: true }) };
  };

  // ---- WebLLM
  const record = webllm.prebuiltAppConfig.model_list.find((m) => m.model_id === WEBLLM_MODEL);
  if (!record) {
    const qwen = webllm.prebuiltAppConfig.model_list.map((m) => m.model_id).filter((id) => /qwen3-0\.6b/i.test(id));
    throw new Error(`WebLLM ${WEBLLM_VERSION} has no ${WEBLLM_MODEL}. Its Qwen3-0.6B builds: ${qwen.join(", ")}`);
  }
  // Weight bytes, from the model's tensor cache on Hugging Face (all of it is read once per token;
  // the embedding table doubles as the output table).
  const base = record.model.replace(/\/?$/, "/") + "resolve/main/";
  let cache = null;
  for (const name of ["tensor-cache.json", "ndarray-cache.json"]) {
    const res = await fetch(base + name);
    if (res.ok) { cache = await res.json(); break; }
  }
  const webllmBytes = cache ? cache.records.reduce((a, r) => a + r.nbytes, 0) : null;
  log(`WebLLM ${WEBLLM_VERSION}: ${WEBLLM_MODEL}${webllmBytes ? `, ${(webllmBytes / 1e6).toFixed(0)} MB of weights` : ""}; loading…`);
  const engine = await webllm.CreateMLCEngine(WEBLLM_MODEL, { logLevel: "WARN" });
  R.webllm = { version: WEBLLM_VERSION, model: WEBLLM_MODEL, weightBytes: webllmBytes, runs: [] };

  // WebLLM gets the same prompt text, already in chat form (its chat API would add a system prompt
  // and leave thinking on), through its plain completions API.
  const theirs = async (n) => {
    let usage = null, text = "";
    const stream = await engine.completions.create({
      prompt: promptText,
      stream: true, stream_options: { include_usage: true },
      temperature: 0, max_tokens: n, ignore_eos: true,
    });
    const r = await timeStream(
      (async function* () {
        for await (const c of stream) {
          if (c.usage) usage = c.usage;
          if (c.choices?.length) text += c.choices[0].text ?? c.choices[0].delta?.content ?? "";
          yield c;
        }
      })(),
      (c) => (c.choices?.length ? 1 : 0),
    );
    await engine.resetChat();
    return {
      ...r,
      // WebLLM may hold back a token until a whole character is ready, so count from its usage.
      tokens: usage?.completion_tokens ?? r.tokens,
      chunks: r.tokens,
      tokensPerSecond: usage ? ((usage.completion_tokens - 1) * r.tokensPerSecond) / Math.max(1, r.tokens - 1) : r.tokensPerSecond,
      promptTokens: usage?.prompt_tokens,
      ownReadout: usage?.extra?.decode_tokens_per_s,
      text,
    };
  };

  // ---- warm up both (shader compilation, first-use allocations), then alternate
  log("warming up…");
  await ours(16); await ours(TOKENS);
  await theirs(16); await theirs(TOKENS);
  if (TRACE) {
    const traced = async (name, fn) => {
      resetTrace(); T.on = true;
      const r = await fn(TOKENS);
      T.on = false;
      const s = { ...traceSummary(r.tokens), tokensPerSecond: r.tokensPerSecond, msPerToken: 1000 / r.tokensPerSecond };
      log(`\n${name} (traced, ${r.tokens} tokens):`);
      log(`  ${s.msPerToken.toFixed(2)} ms per token; per token: ${s.dispatchesPerToken.toFixed(0)} GPU jobs in ${s.passesPerToken.toFixed(2)} compute passes, ${s.submitsPerToken.toFixed(2)} submissions, ${s.writesPerToken.toFixed(1)} uploads,`);
      log(`  ${s.readsPerToken.toFixed(2)} waits for the GPU (${(s.bytesReadPerToken / 1024).toFixed(1)} KB read back), ${s.msFromAnswerToNextSubmitPerToken.toFixed(2)} ms from an answer to the next submission`);
      log(`  between answers (${s.cycles}): ${s.msSendingPerCycle?.toFixed(2)} ms sending the next work, then ${s.msGpuAfterLastSubmitPerCycle?.toFixed(2)} ms until the GPU's answer`);
      return s;
    };
    R.trace = { thisEngine: await traced("this engine", ours), webllm: await traced("WebLLM", theirs) };
    T.split = true;
    await ours(16); // warm-up in the new shape
    R.trace.thisEngineOnePassPerJob = await traced("this engine, one compute pass per GPU job", ours);
    T.split = false;
    const extra = R.trace.thisEngineOnePassPerJob.msPerToken - R.trace.thisEngine.msPerToken;
    const perPass = (1000 * extra) / (R.trace.thisEngineOnePassPerJob.passesPerToken - R.trace.thisEngine.passesPerToken);
    R.trace.usPerExtraPass = perPass;
    log(`\none pass per job costs this engine ${extra.toFixed(2)} ms per token: about ${perPass.toFixed(1)} µs per extra pass`);
    // Waiting for every token before sending the next, as WebLLM does, with the same fast kernels.
    model.setOptions({ ...best.opts, kv16: true, gpuLoop: false });
    await ours(16);
    R.trace.thisEngineWaitEachToken = await traced("this engine, waiting for each token", ours);
    model.setOptions({ ...best.opts, kv16: true });
    log(`\nwaiting for each token costs this engine ${(R.trace.thisEngineWaitEachToken.msPerToken - R.trace.thisEngine.msPerToken).toFixed(2)} ms per token`);
    R.trace.deviceFeatures = T.devices;
    log(`\nWebGPU features each device asked for (this engine first): ${JSON.stringify(T.devices)}`);
    R.done = true;
    return;
  }
  log("\nrun  this engine tok/s (own readout)   WebLLM tok/s (own readout)   WebLLM tokens/chunks");
  for (let i = 0; i < RUNS; i++) {
    const a = await ours(TOKENS);
    const b = await theirs(TOKENS);
    R.thisEngine.runs.push(a);
    R.webllm.runs.push(b);
    log(`${String(i + 1).padStart(3)}   ${a.tokensPerSecond.toFixed(1).padStart(8)} (${a.ownReadout.toFixed(1)})${" ".repeat(16)}${b.tokensPerSecond.toFixed(1).padStart(8)} (${b.ownReadout?.toFixed(1) ?? "–"})${" ".repeat(13)}${b.tokens}/${b.chunks}`);
  }
  const mA = median(R.thisEngine.runs.map((r) => r.tokensPerSecond));
  const mB = median(R.webllm.runs.map((r) => r.tokensPerSecond));
  R.thisEngine.medianTokensPerSecond = mA;
  R.webllm.medianTokensPerSecond = mB;
  R.webllm.promptTokens = R.webllm.runs[0].promptTokens;
  R.ratio = mA / mB;
  const gbs = (tps, bytes) => (bytes ? ` (${((tps * bytes) / 1e9).toFixed(0)} GB/s of weights)` : "");
  log(`\nmedian: this engine ${mA.toFixed(1)} tok/s${gbs(mA, R.thisEngine.weightBytesPerToken)}, WebLLM ${mB.toFixed(1)} tok/s${gbs(mB, webllmBytes)}: ${R.ratio.toFixed(2)}×`);
  log(`prompt tokens: this engine ${promptIds.length}, WebLLM ${R.webllm.promptTokens}`);
  log(`\nthis engine's answer: ${JSON.stringify(R.thisEngine.runs[0].text.slice(0, 160))}`);
  log(`WebLLM's answer:      ${JSON.stringify(R.webllm.runs[0].text.slice(0, 160))}`);
  R.done = true;
}

main().catch((e) => { log(`ERROR: ${e.stack || e}`); R.error = String(e.stack || e); R.done = true; });

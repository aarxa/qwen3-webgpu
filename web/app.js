// The explainer page: load a model, chat with it, flip engine switches live, and look at
// measurements (recorded ones, or fresh ones from this GPU).

import { GPU, initGPU } from "./engine/gpu.js";
import { loadQuantized, loadSafetensors } from "./engine/weights.js";
import { cachedBytes, clearCachedWeights } from "./engine/stream.js";
import { Qwen3GPU } from "./engine/model.js";
import { weightBytesPerToken } from "./engine/stats.js";
import { Tokenizer, chatPrompt } from "./engine/tokenizer.js";
import { ladderFor, LADDER, measure, measurePrefill, NO_CACHE } from "./engine/measure.js";
import { barChart, tableView } from "./charts.js";

// Where the model folders live: Qwen3-0.6B (config, tokenizer, original weights) and the
// Qwen3-0.6B-q8 / -q4 folders made by tools/export_quant.py. Run locally, that's ../models; the
// published page reads them from Hugging Face. Override with ?models=<url>.
const params = new URLSearchParams(location.search);
const HOSTED = "https://huggingface.co/Aarxa/qwen3-0.6b-webgpu/resolve/main";
const MODELS = (params.get("models") || (location.hostname.endsWith("github.io") ? HOSTED : "../models")).replace(/\/$/, "");
const BASE = `${MODELS}/Qwen3-0.6B`;
// The hosted copy leaves out the original 16-bit weights (1.5 GB); those stream from Qwen's own repo.
const BF16_URL = MODELS.startsWith("https://huggingface.co/")
  ? "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors"
  : `${BASE}/model.safetensors`;
const FORMATS = {
  q8: { label: "8-bit", dir: `${MODELS}/Qwen3-0.6B-q8` },
  q4: { label: "4-bit", dir: `${MODELS}/Qwen3-0.6B-q4` },
  bf16: { label: "16-bit", dir: BASE },
};
const MAX_CTX = 2048;
// Peak memory bandwidth of the machine the recorded numbers come from (Apple M4 Pro), for the
// "fastest the memory allows" line on the speed-up chart.
const REF_PEAK_GBS = 273;
const $ = (id) => document.getElementById(id);
const fmtInt = (n) => Math.round(n).toLocaleString("en-US");
const fmtMs = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`);
const fmtMB = (b) => (b >= 1e9 ? `${(b / 1e9).toFixed(2)} GB` : `${(b / 1e6).toFixed(b < 1e7 ? 1 : 0)} MB`);

const S = {
  gpu: null, cfg: null, tok: null, model: null, format: null, bytesPerToken: 0,
  choice: "q8", busy: "", abort: null, last: null, lens: null, lensSel: -1,
  ref: null, quant: null, measured: {}, profileMeasured: null,
};

// ------------------------------------------------------------------------------------------
// Busy state: one long job at a time (loading, generating, measuring, recording).

function setBusy(what) {
  S.busy = what;
  const loaded = !!S.model;
  $("load").disabled = !!what;
  $("generate").disabled = !!what || !loaded;
  $("stop").disabled = what !== "generate";
  $("time-run").disabled = !!what || !loaded;
  $("ladder-run").disabled = !!what || !loaded;
  $("lens-run").disabled = !!what || !loaded || !S.last;
  for (const b of document.querySelectorAll(".fmt")) b.disabled = !!what;
  const lockSwitches = what && what !== "generate";
  for (const b of document.querySelectorAll("#switches button, #switches input")) b.disabled = !loaded || lockSwitches;
  if (loaded && !S.model.hasSubgroups) {
    document.querySelector('[data-opt="matvec"] [data-v="subgroup"]').disabled = true;
    document.querySelector('#switches input[data-opt="batchPrefill"]').disabled = true;
    document.querySelector('#switches input[data-opt="shortAttn"]').disabled = true;
  }
}

// ------------------------------------------------------------------------------------------
// Loading.

for (const b of document.querySelectorAll(".fmt")) {
  b.addEventListener("click", () => {
    S.choice = b.dataset.format;
    for (const o of document.querySelectorAll(".fmt")) o.setAttribute("aria-pressed", String(o === b));
    $("load").textContent = S.model ? (S.choice === S.format ? "Reload" : `Switch to ${FORMATS[S.choice].label}`) : "Load model";
  });
}

$("load").addEventListener("click", load);

// Weights stay in the browser's Cache Storage after the first download (see engine/stream.js).
async function showSaved() {
  const bytes = await cachedBytes().catch(() => 0);
  $("saved").hidden = !bytes;
  $("saved-size").textContent = bytes ? fmtMB(bytes) : "";
}
$("forget").addEventListener("click", async () => {
  await clearCachedWeights();
  showSaved();
});

async function load() {
  const fmt = S.choice;
  setBusy("load");
  const bar = $("progress"), label = $("load-label");
  bar.hidden = false;
  bar.firstElementChild.style.width = "0%";
  try {
    if (!S.gpu) S.gpu = new GPU(await initGPU());
    if (!S.cfg) S.cfg = await (await fetch(`${BASE}/config.json`)).json();
    const tokP = S.tok ? Promise.resolve(S.tok) : Tokenizer.fromUrl(`${BASE}/tokenizer.json`);
    if (S.model) {
      S.model.destroy();
      S.model = null;
    }
    const t0 = performance.now();
    const onProgress = (n, total, fromCache) => {
      bar.firstElementChild.style.width = total ? `${(100 * n) / total}%` : "0%";
      const verb = fromCache ? "Reading saved" : "Downloading";
      label.textContent = `${verb} ${FORMATS[fmt].label} weights: ${fmtMB(n)}${total ? ` of ${fmtMB(total)}` : ""}`;
    };
    const { device } = S.gpu;
    const weights = fmt === "bf16"
      ? await loadSafetensors(device, BF16_URL, S.cfg, onProgress)
      : await loadQuantized(device, FORMATS[fmt].dir, onProgress);
    label.textContent = "Compiling GPU kernels…";
    S.tok = await tokP;
    S.model = await Qwen3GPU.create(S.gpu, S.cfg, weights, { maxCtx: MAX_CTX, validVocab: S.tok.vocabSize });
    S.format = fmt;
    S.bytesPerToken = weightBytesPerToken(S.model.d, weights);
    S.last = null;
    bar.firstElementChild.style.width = "100%";
    const from = weights.fromCache ? " from this browser's saved copy" : "";
    label.textContent = `${FORMATS[fmt].label} weights on the GPU in ${((performance.now() - t0) / 1000).toFixed(1)} s${from}. ${fmtMB(S.bytesPerToken)} read per token.`;
    weights.stored.then(showSaved);
    $("loader").classList.add("compact");
    $("load").textContent = "Reload";
    $("chat").hidden = false;
    $("tps-sub").textContent = "Press generate.";
    syncSwitches();
    selectLadderFormat(fmt);
  } catch (e) {
    console.error(e);
    label.textContent = `Couldn't load: ${e.message}`;
  } finally {
    bar.hidden = true;
    setBusy("");
  }
}

// ------------------------------------------------------------------------------------------
// Engine switches.

function syncSwitches() {
  const o = S.model?.options;
  if (!o) return;
  for (const b of document.querySelectorAll('[data-opt="matvec"] button')) b.setAttribute("aria-pressed", String(b.dataset.v === o.matvec));
  for (const i of document.querySelectorAll("#switches input[data-opt]")) i.checked = !!o[i.dataset.opt];
  // The one-job attention is part of the fused path: without fusion it has no effect.
  document.querySelector('#switches input[data-opt="shortAttn"]').checked = !!(o.shortAttn && o.fused && S.model.hasSubgroups);
}

for (const b of document.querySelectorAll('[data-opt="matvec"] button')) {
  b.addEventListener("click", () => {
    S.model?.setOptions({ matvec: b.dataset.v });
    syncSwitches();
  });
}
for (const i of document.querySelectorAll("#switches input[data-opt]")) {
  i.addEventListener("change", () => {
    const opt = i.dataset.opt;
    if (opt === "fused" && i.checked && S.model.options.matvec === "naive") S.model.setOptions({ matvec: "fast" });
    if (opt === "shortAttn" && i.checked && !S.model.options.fused) {
      S.model.setOptions({ fused: true, ...(S.model.options.matvec === "naive" ? { matvec: "fast" } : {}) });
    }
    S.model?.setOptions({ [opt]: i.checked });
    syncSwitches();
  });
}

// ------------------------------------------------------------------------------------------
// Chat.

for (const [id, fmt] of [["temp", (v) => v.toFixed(2)], ["minp", (v) => v.toFixed(2)], ["maxtok", (v) => String(v)]]) {
  const input = $(id);
  const show = () => { $(`${id}-v`).textContent = fmt(Number(input.value)); };
  input.addEventListener("input", show);
  show();
}

$("generate").addEventListener("click", generate);
$("stop").addEventListener("click", () => S.abort?.abort());
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !S.busy && S.model) generate();
});

async function generate() {
  const text = $("prompt").value.trim();
  if (!text || !S.model) return;
  const tok = S.tok, model = S.model;
  const thinking = $("think").checked;
  const ids = tok.encode(chatPrompt([{ role: "user", content: text }], { thinking }));
  const kv = model.options.kvCache;
  let maxNew = Number($("maxtok").value);
  if (!kv) maxNew = Math.min(maxNew, 48);
  if (ids.length >= MAX_CTX - 1) {
    $("output").textContent = "That prompt is too long for this demo's 2,048-token window.";
    return;
  }

  const thinkOpen = tok.tokenToId("<think>"), thinkClose = tok.tokenToId("</think>");
  const decoder = tok.createDecoder({ skipSpecialTokens: true });
  const out = $("output");
  out.replaceChildren();
  let span = document.createElement("span");
  out.append(span);
  const cursor = document.createElement("span");
  cursor.className = "cursor";
  out.append(cursor);
  let answerStarted = false;

  S.abort = new AbortController();
  S.last = null;
  setBusy("generate");
  const produced = [];
  const times = [];
  let lastStats = null;
  let dirty = false;
  // The cache format is fixed when the answer starts, so read it now (2 or 4 bytes a number).
  const kvPerToken = model.d.L * 2 * model.d.KVW * (model.options.kv16 ? 2 : 4);
  const render = () => {
    dirty = false;
    if (!lastStats) return;
    const n = times.length;
    const w = Math.min(n, 32);
    const rolling = w > 1 ? ((w - 1) * 1000) / (times[n - 1] - times[n - w]) : 0;
    const tps = S.busy === "generate" ? rolling : lastStats.tokensPerSecond;
    $("tps").firstChild.textContent = tps ? fmtInt(tps) : "–";
    $("ttft").textContent = fmtMs(lastStats.prefillMs);
    $("ntok").textContent = fmtInt(produced.length);
    $("gbs").textContent = kv && tps ? `${fmtInt((tps * S.bytesPerToken) / 1e9)} GB/s` : "–";
    $("kv").textContent = kv ? fmtMB((ids.length + produced.length) * kvPerToken) : "off";
  };
  $("tps-sub").textContent = `${FORMATS[S.format].label} · ${ids.length} prompt tokens`;

  try {
    const seed = (Math.random() * 2 ** 32) >>> 0;
    const gen = model.generate(ids, {
      maxNewTokens: maxNew,
      temperature: Number($("temp").value),
      minP: Number($("minp").value),
      seed,
      signal: S.abort.signal,
    });
    for await (const t of gen) {
      produced.push(t.id);
      times.push(performance.now());
      lastStats = t;
      if (t.id === thinkOpen) {
        span = document.createElement("span");
        span.className = "think";
        out.insertBefore(span, cursor);
        continue;
      }
      if (t.id === thinkClose) {
        span = document.createElement("span");
        out.insertBefore(span, cursor);
        answerStarted = false;
        continue;
      }
      let s = decoder.push(t.id);
      if (!answerStarted && span.className !== "think") {
        s = s.replace(/^\s+/, "");
        if (s) answerStarted = true;
      }
      if (s) span.textContent += s;
      if (!dirty) {
        dirty = true;
        requestAnimationFrame(render);
      }
    }
    span.textContent += decoder.flush();
  } catch (e) {
    console.error(e);
    span.textContent += `\n[error: ${e.message}]`;
  } finally {
    cursor.remove();
    S.busy = "";
    render();
    const n = produced.length;
    if (lastStats && n > 1) {
      $("tps-sub").textContent = `average of ${fmtInt(n - 1)} tokens · ${FORMATS[S.format].label} · ${describeOptions(model.options)}`;
    }
    S.last = { ids: [...ids, ...produced], promptLen: ids.length };
    setBusy("");
    $("lens-status").textContent = "Ready to record the last conversation.";
  }
}

function describeOptions(o) {
  const mv = { naive: "1 thread/row", fast: "workgroup", subgroup: "subgroup" }[o.matvec];
  const fusion = !o.fused ? "unfused" : o.shortAttn ? "fused, one-job attention" : "fused";
  return [mv + " kernel", fusion, o.gpuLoop ? "queued" : "waiting",
    !o.kvCache ? "no KV cache" : o.kv16 ? "16-bit KV cache" : "32-bit KV cache"].join(", ");
}

// ------------------------------------------------------------------------------------------
// Where the time goes.

const GROUP_INFO = {
  "embedding lookup": ["Embedding lookup", "one row of the 151,936-row table"],
  "norms": ["RMS norms", "separate kernels when not fused"],
  "q, k, v projections": ["Q, K, V projections", "1,024 → 4,096 per layer"],
  "q/k norm, RoPE, cache write": ["Q/K norm, RoPE, cache write", "per-head norm, rotary position, append to KV cache"],
  "attention": ["Attention", "scores, softmax, weighted sum over the KV cache (in one job while short, with the q/k norm and RoPE)"],
  "output projection": ["Attention output", "2,048 → 1,024 per layer"],
  "residual adds": ["Residual adds", "separate kernels when not fused"],
  "MLP gate and up": ["MLP gate and up", "1,024 → 2 × 3,072 per layer, then SiLU"],
  "MLP down": ["MLP down", "3,072 → 1,024 per layer"],
  "output scores": ["Output scores", "1,024 → 151,936: one score per vocabulary entry"],
  "pick next token": ["Pick next token", "argmax, or min-p + sampling"],
  "next position": ["Next position", "advance the GPU-side counter"],
};

// Bytes a job reads per token, to turn its time into GB/s (Qwen3-0.6B shapes).
function groupBytes(group, format, ctx, kv16) {
  const lb = { bf16: 16, q8: 8, q4: 4 }[format], eb = format === "bf16" ? 16 : 8;
  const mat = (rows, k, bits) => (rows * k * bits) / 8 + (bits < 16 ? (rows * k) / 16 : 0);
  switch (group) {
    case "q, k, v projections": return 28 * mat(4096, 1024, lb);
    case "output projection": return 28 * mat(1024, 2048, lb);
    case "MLP gate and up": return 28 * mat(6144, 1024, lb);
    case "MLP down": return 28 * mat(1024, 3072, lb);
    case "output scores": return mat(151936, 1024, eb);
    case "attention": return 28 * ctx * 2 * 1024 * (kv16 ? 2 : 4);
    default: return 0;
  }
}

// The context menu's value is "<positions>|<KV cache bits>".
const timeChoice = () => {
  const [ctx, bits] = $("time-ctx").value.split("|").map(Number);
  return { ctx, kv16: bits === 16 };
};

function drawTime() {
  const { ctx, kv16 } = timeChoice();
  const same = (p) => p?.contextLength === ctx && !!p.kv16 === kv16;
  const measured = same(S.profileMeasured) ? S.profileMeasured : null;
  const ref = S.ref?.formats?.q8?.profiles?.find(same);
  const prof = measured || ref;
  const box = $("time-chart");
  if (!prof) {
    box.textContent = S.model ? "Press “Profile this GPU”." : "No recorded measurements found.";
    return;
  }
  const format = measured ? measured.format : "q8";
  const total = prof.groups.reduce((a, g) => a + g.ms, 0);
  $("time-caption").textContent = measured
    ? `Measured on this GPU just now: ${FORMATS[format].label}, ${describeOptions(measured.options)}, ${fmtInt(ctx)} positions of context.`
    : `Measured on an ${S.ref.device}, 8-bit weights, fastest settings, ${kv16 ? 16 : 32}-bit KV cache, ${fmtInt(ctx)} positions of context.`;
  $("time-foot").textContent = `One whole token: ${prof.stepMs.toFixed(2)} ms (${fmtInt(1000 / prof.stepMs)} tokens/s), ${prof.dispatches} dispatches. The jobs timed one at a time add up to ${total.toFixed(2)} ms; the difference is the GPU switching between kernels.`;
  const rows = prof.groups.map((g) => {
    const [label, detail] = GROUP_INFO[g.group] || [g.group, ""];
    const bytes = groupBytes(g.group, format, ctx, !!prof.kv16);
    const tip = [
      ["of each token", `${((100 * g.ms) / total).toFixed(1)}%`],
      ["dispatches", String(g.dispatches)],
      ["each", `${((1000 * g.ms) / g.dispatches).toFixed(1)} µs`],
    ];
    if (bytes) tip.push(["read", `${fmtMB(bytes)} at ${fmtInt(bytes / g.ms / 1e6)} GB/s`]);
    return { label, detail, value: g.ms, valueText: `${g.ms.toFixed(2)} ms`, tipTitle: `${g.ms.toFixed(3)} ms`, tip,
             ms: g.ms.toFixed(3), share: `${((100 * g.ms) / total).toFixed(1)}%`, n: String(g.dispatches), gbs: bytes ? fmtInt(bytes / g.ms / 1e6) : "" };
  });
  if ($("time-table").getAttribute("aria-pressed") === "true") {
    tableView(box, [{ key: "label", label: "Job" }, { key: "ms", label: "ms per token" }, { key: "share", label: "Share" },
      { key: "n", label: "Dispatches" }, { key: "gbs", label: "GB/s read" }], rows);
  } else {
    barChart(box, rows, { unit: "ms per token", fmtTick: (v) => (v === 0 ? "0" : v.toFixed(v < 1 ? 1 : 0)) });
  }
}

$("time-ctx").addEventListener("change", drawTime);
$("time-table").addEventListener("click", (e) => {
  const b = e.currentTarget;
  b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
  b.textContent = b.getAttribute("aria-pressed") === "true" ? "Chart" : "Table";
  drawTime();
});
$("time-run").addEventListener("click", async () => {
  setBusy("profile");
  $("time-foot").textContent = "Profiling…";
  try {
    const { ctx, kv16 } = timeChoice();
    const was = S.model.options.kv16;
    S.model.setOptions({ kv16 });
    try {
      const prof = await S.model.profile({ contextLength: ctx });
      S.profileMeasured = { ...prof, format: S.format, options: { ...S.model.options } };
    } finally {
      S.model.setOptions({ kv16: was });
    }
  } catch (e) {
    console.error(e);
  } finally {
    setBusy("");
    drawTime();
  }
});

// ------------------------------------------------------------------------------------------
// The optimization ladder.

let ladderFormat = "q8";
function selectLadderFormat(f) {
  ladderFormat = f;
  for (const b of document.querySelectorAll("#ladder-fmt button")) b.setAttribute("aria-pressed", String(b.dataset.v === f));
  drawLadder();
}
for (const b of document.querySelectorAll("#ladder-fmt button")) b.addEventListener("click", () => selectLadderFormat(b.dataset.v));

function drawLadder() {
  const measured = S.measured[ladderFormat];
  const ref = S.ref?.formats?.[ladderFormat];
  const data = measured || ref;
  const box = $("ladder-chart");
  if (!data?.ladder?.length) {
    box.textContent = "No recorded measurements for this format yet.";
    return;
  }
  const label = FORMATS[ladderFormat].label;
  $("ladder-caption").textContent = measured
    ? `Measured on this GPU just now, ${label} weights, ${data.ladder[0].tokens} new tokens.`
    : `Measured on an ${S.ref.device}, ${label} weights, ${data.ladder[0].tokens} new tokens.`;
  const rungs = [...data.ladder, ...(data.noCache ? [{ ...data.noCache, ghost: true }] : [])];
  const info = Object.fromEntries([...LADDER, NO_CACHE].map((r) => [r.key, r]));
  const first = data.ladder[0].tokensPerSecond;
  const rows = rungs.map((r) => {
    const tip = [
      ["times the first rung", `${(r.tokensPerSecond / first).toFixed(2)}×`],
      ["first token after", fmtMs(r.prefillMs)],
      ["GPU dispatches per token", String(r.dispatches)],
    ];
    if (r.gbPerSecond) tip.splice(1, 0, ["of weights read", `${fmtInt(r.gbPerSecond)} GB/s`]);
    return {
      label: info[r.key]?.name || r.name, detail: info[r.key]?.detail, value: r.tokensPerSecond, ghost: r.ghost,
      valueText: `${r.tokensPerSecond.toFixed(r.tokensPerSecond < 20 ? 1 : 0)} tok/s`, tipTitle: `${r.tokensPerSecond.toFixed(1)} tokens/s`, tip,
      tps: r.tokensPerSecond.toFixed(1), gbs: r.gbPerSecond ? fmtInt(r.gbPerSecond) : "–", pre: fmtMs(r.prefillMs), n: String(r.dispatches),
    };
  });
  if ($("ladder-table").getAttribute("aria-pressed") === "true") {
    tableView(box, [{ key: "label", label: "Setup" }, { key: "tps", label: "Tokens/s" }, { key: "gbs", label: "GB/s" },
      { key: "pre", label: "First token" }, { key: "n", label: "Dispatches" }], rows);
  } else {
    const ceiling = !measured && data.bytesPerToken ? (REF_PEAK_GBS * 1e9) / data.bytesPerToken : 0;
    const ref = ceiling ? { value: ceiling, label: `memory limit ${fmtInt(ceiling)} tok/s` } : null;
    barChart(box, rows, { unit: "tokens per second", fmtTick: (v) => fmtInt(v), ref });
  }
  const best = data.ladder.at(-1).tokensPerSecond;
  const limit = !measured && data.bytesPerToken
    ? ` The dashed line is the memory limit: ${REF_PEAK_GBS} GB/s divided by ${fmtMB(data.bytesPerToken)} read per token.`
    : "";
  $("ladder-foot").textContent = `${(best / first).toFixed(1)}× from the first rung to the last. The dithered bar is the best kernels with the KV cache switched off: every token recomputes the whole conversation.${limit}`;
  drawPrompt();
}

// Prompt time, one position at a time against batched, for the format the ladder shows.
function drawPrompt() {
  const measured = S.measured[ladderFormat]?.prefill;
  const data = measured || S.ref?.formats?.[ladderFormat]?.prefill;
  const box = $("prompt-chart");
  if (!data?.length) {
    box.textContent = "No recorded measurements for this format yet.";
    $("prompt-foot").textContent = "";
    return;
  }
  const label = FORMATS[ladderFormat].label;
  $("prompt-caption").textContent = measured
    ? `Time to the first new token, measured on this GPU just now, ${label} weights.`
    : `Time to the first new token, measured on an ${S.ref.device}, ${label} weights.`;
  const rows = [];
  for (const p of data) {
    for (const [how, ms, ghost] of [["one position at a time", p.serialMs, true], ["in batches", p.batchedMs, false]]) {
      if (ms == null) continue;
      rows.push({
        label: `${fmtInt(p.tokens)}-token prompt`, detail: how, value: ms, ghost, valueText: fmtMs(ms),
        tipTitle: `${fmtInt(p.tokens)} tokens ${how}`,
        tip: [["prompt tokens per second", fmtInt((1000 * p.tokens) / ms)]],
      });
    }
  }
  barChart(box, rows, { unit: "milliseconds, shorter is better", fmtTick: (v) => fmtInt(v) });
  const last = data.filter((p) => p.batchedMs).at(-1);
  $("prompt-foot").textContent = last
    ? `Batches are ${(last.serialMs / last.batchedMs).toFixed(1)}× faster at ${fmtInt(last.tokens)} tokens. The dithered bars run the prompt one position at a time; the solid ones in batches of up to 256 positions.`
    : "This GPU has no 32-wide subgroups, so the prompt goes one position at a time.";
}

$("ladder-table").addEventListener("click", (e) => {
  const b = e.currentTarget;
  b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
  b.textContent = b.getAttribute("aria-pressed") === "true" ? "Chart" : "Table";
  drawLadder();
});

$("ladder-run").addEventListener("click", async () => {
  setBusy("measure");
  selectLadderFormat(S.format);
  const model = S.model;
  const prompt = S.tok.encode(chatPrompt([{ role: "user", content: "Write a haiku about the ocean." }]));
  const result = { ladder: [] };
  try {
    const rungs = ladderFor(model);
    for (const [i, rung] of rungs.entries()) {
      $("ladder-foot").textContent = `Measuring ${i + 1} of ${rungs.length + 1}: ${rung.name}…`;
      result.ladder.push(await rowFor(model, prompt, rung, 64));
    }
    $("ladder-foot").textContent = "Measuring without the KV cache…";
    result.noCache = await rowFor(model, prompt, NO_CACHE, 24);
    $("ladder-foot").textContent = "Measuring the prompt, one position at a time and in batches…";
    model.setOptions(ladderFor(model).at(-1).opts);
    result.prefill = await measurePrefill(model, prompt, [64, 256], { runs: 2 });
    S.measured[S.format] = result;
  } catch (e) {
    console.error(e);
  } finally {
    syncSwitches();
    setBusy("");
    drawLadder();
  }
});

async function rowFor(model, prompt, rung, tokens) {
  const r = await measure(model, prompt, rung.opts, { tokens, runs: 3 });
  const saved = { ...model.options };
  model.setOptions(rung.opts);
  const dispatches = model._steps({ head: true, pos: prompt.length }).length; // at the first new token
  model.setOptions(saved);
  const gbPerSecond = rung.opts.kvCache ? (r.tokensPerSecond * S.bytesPerToken) / 1e9 : null;
  return { key: rung.key, name: rung.name, ...r, gbPerSecond, dispatches };
}

// ------------------------------------------------------------------------------------------
// Attention lens.

for (let l = 1; l <= 28; l++) {
  const o = document.createElement("option");
  o.value = String(l - 1);
  o.textContent = `layer ${l}`;
  $("lens-layer").append(o);
}

$("lens-run").addEventListener("click", async () => {
  if (!S.last) return;
  setBusy("lens");
  $("lens-status").textContent = "Recording…";
  try {
    const t0 = performance.now();
    S.lens = await S.model.recordAttention(S.last.ids);
    S.lens.ids = S.last.ids.slice(0, S.lens.n);
    S.lens.promptLen = S.last.promptLen;
    const cut = S.last.ids.length > S.lens.n ? ` (the first ${S.lens.n} of ${S.last.ids.length})` : "";
    $("lens-status").textContent = `${S.lens.n} tokens${cut} through 28 layers in ${fmtMs(performance.now() - t0)}. Point at a token.`;
    buildLensText();
    selectLens(S.lens.n - 1);
  } catch (e) {
    console.error(e);
    $("lens-status").textContent = `Couldn't record: ${e.message}`;
  } finally {
    setBusy("");
  }
});

function buildLensText() {
  const box = $("lens-text");
  box.replaceChildren();
  const dec = S.tok.createDecoder({ skipSpecialTokens: false });
  S.lens.spans = S.lens.ids.map((id, p) => {
    const s = document.createElement("span");
    s.className = "tok";
    const text = dec.push(id);
    if (S.tok.isSpecial(id)) s.classList.add("special");
    if (text.includes("\n")) s.classList.add("nl");
    if (p >= S.lens.promptLen) s.classList.add("out");
    s.textContent = text;
    s.dataset.p = String(p);
    box.append(s);
    return s;
  });
}

function lensRow(p) {
  const L = S.lens.layers;
  const base = (p * (p + 1)) / 2;
  const layer = $("lens-layer").value;
  const row = new Float32Array(p + 1);
  if (layer === "all") {
    for (const lay of L) for (let t = 0; t <= p; t++) row[t] += lay[base + t] / L.length;
  } else {
    const lay = L[Number(layer)];
    for (let t = 0; t <= p; t++) row[t] = lay[base + t];
  }
  return row;
}

function selectLens(p) {
  if (!S.lens) return;
  p = Math.max(0, Math.min(S.lens.n - 1, p));
  S.lensSel = p;
  const row = lensRow(p);
  const skipSink = $("lens-sink").checked && p > 0;
  let max = 0;
  for (let t = skipSink ? 1 : 0; t <= p; t++) max = Math.max(max, row[t]);
  S.lens.spans.forEach((s, t) => {
    s.classList.toggle("sel", t === p);
    if (t > p) {
      s.style.background = "";
      s.style.color = "";
      s.style.opacity = "0.3";
      return;
    }
    s.style.opacity = "";
    const a = Math.min(1, max ? row[t] / max : 0);
    s.style.background = a > 0.01 ? `color-mix(in srgb, var(--ink) ${(a * 100).toFixed(0)}%, transparent)` : "";
    s.style.color = a > 0.55 ? "var(--paper)" : "";
  });

  // Side panel: the most-attended tokens, values first.
  const side = $("lens-side");
  side.replaceChildren();
  const words = (t) => S.tok.decode([S.lens.ids[t]]).replace(/\n/g, "↵").replace(/\t/g, "⇥") || "·";
  const head = document.createElement("p");
  const where = p >= S.lens.promptLen ? "in the answer" : "in the prompt";
  head.textContent = `Token ${p} (“${words(p)}”, ${where}) looked at:`;
  const list = document.createElement("ol");
  list.className = "toplist";
  const order = Array.from(row, (v, t) => [v, t]).sort((a, b) => b[0] - a[0]).slice(0, 8);
  for (const [v, t] of order) {
    const li = document.createElement("li");
    const pct = document.createElement("span");
    pct.className = "p";
    pct.textContent = `${(v * 100).toFixed(1)}%`;
    const w = document.createElement("span");
    w.className = "w";
    w.textContent = `#${t}  ${words(t)}`;
    li.append(pct, w);
    list.append(li);
  }
  const note = document.createElement("p");
  note.className = "muted";
  const layer = $("lens-layer").value;
  note.textContent = `${layer === "all" ? "Average of all 28 layers" : `Layer ${Number(layer) + 1}`}, averaged over 16 heads. Arrow keys move one token.`;
  side.append(head, list, note);
}

$("lens-text").addEventListener("pointerover", (e) => {
  const p = e.target?.dataset?.p;
  if (p != null) selectLens(Number(p));
});
$("lens-text").addEventListener("keydown", (e) => {
  if (!S.lens) return;
  if (e.key === "ArrowLeft") { selectLens(S.lensSel - 1); e.preventDefault(); }
  if (e.key === "ArrowRight") { selectLens(S.lensSel + 1); e.preventDefault(); }
});
$("lens-layer").addEventListener("change", () => selectLens(S.lensSel));
$("lens-sink").addEventListener("change", () => selectLens(S.lensSel));

// ------------------------------------------------------------------------------------------
// Smaller weights table.

function drawQuant() {
  const body = document.querySelector("#quant-table tbody");
  body.replaceChildren();
  const ref = S.ref?.formats || {};
  const speed = (f) => {
    const l = ref[f]?.ladder;
    return l?.length ? fmtInt(l.at(-1).tokensPerSecond) : "–";
  };
  const read = (f) => (ref[f]?.bytesPerToken ? fmtMB(ref[f].bytesPerToken) : "–");
  const q = Object.fromEntries((S.quant?.rows || []).map((r) => [r.format, r]));
  const rows = [
    ["16-bit (original)", read("bf16"), speed("bf16"), "100%", "0"],
    ["8-bit", read("q8"), speed("q8"), q["q8 (shipped)"], null],
    ["4-bit, 8-bit output table", read("q4"), speed("q4"), q["q4 (shipped)"], null],
    ["4-bit, plain rounding (not used)", "", "", q["q4, plain rounding"], null],
    ["4-bit, 4-bit output table (not used)", "", "", q["q4, 4-bit output table too"], null],
  ];
  for (const [name, bytes, tps, qr, kl] of rows) {
    const tr = document.createElement("tr");
    const cells = [name, bytes, tps,
      typeof qr === "string" ? qr : qr ? `${(qr.top1 * 100).toFixed(1)}%` : "–",
      kl ?? (qr ? qr.kl.toFixed(3) : "–")];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.append(td);
    }
    body.append(tr);
  }
  if (S.quant) {
    $("quant-foot").textContent = `Quality measured against the 16-bit model at all ${fmtInt(S.quant.positions)} positions of four prompts (tools/quant_eval.py); speed on an ${S.ref?.device || "Apple M4 Pro"}.`;
  }
}

// ------------------------------------------------------------------------------------------
// Start-up: recorded measurements, and a WebGPU check.

async function start() {
  const [ref, quant] = await Promise.all([
    fetch("../results/reference.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch("../results/quant_eval.json").then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  S.ref = ref;
  S.quant = quant;
  if (ref?.formats?.q8?.ladder?.length) {
    $("fact-speed").textContent = `${fmtInt(ref.formats.q8.ladder.at(-1).tokensPerSecond)} tokens/s on an ${ref.device} (8-bit)`;
  }
  drawTime();
  drawLadder();
  drawQuant();
  showSaved();

  if (!navigator.gpu) {
    $("unsupported").hidden = false;
    $("demo").hidden = true;
    return;
  }
  setBusy("");
}

start();

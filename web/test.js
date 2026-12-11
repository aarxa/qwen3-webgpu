// Correctness tests for the GPU engine, against the answer key in golden/ (made by tools/make_golden.py).
// Runs locally or on the published site (weights from Hugging Face, answer key from the repo).

import { GPU, initGPU } from "./engine/gpu.js";
import { loadQuantized, loadSafetensors } from "./engine/weights.js";
import { Qwen3GPU } from "./engine/model.js";
import { SHORT_MAX } from "./engine/kernels.js";
import { BASE, BF16_URL, quantDir } from "./models.js";

const GOLDEN = "../golden";
const CASES = ["chat_capital", "chat_haiku", "raw_fox", "chat_long"];
const EOS = [151645, 151643];
const params = new URLSearchParams(location.search);
const FORMAT = params.get("format") || "bf16";

const out = document.getElementById("log");
const results = { done: false, format: FORMAT, checks: [], log: [] };
window.__results = results;
const log = (s, cls) => {
  results.log.push(s);
  const line = document.createElement("span");
  if (cls) line.className = cls;
  line.textContent = s + "\n";
  out.appendChild(line);
};

function check(name, ok, detail) {
  results.checks.push({ name, ok, detail });
  log(`${ok ? "✓" : "✗"} ${name}  ${detail}`, ok ? "pass" : "fail");
}

const relErr = (got, want) => {
  let maxDiff = 0, maxRef = 0;
  for (let i = 0; i < want.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(got[i] - want[i]));
    maxRef = Math.max(maxRef, Math.abs(want[i]));
  }
  return maxDiff / maxRef;
};
const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);

// 16-bit runs are checked against Hugging Face; 8-bit and 4-bit runs against the NumPy model
// using exactly the same rounded weights (golden/q8, golden/q4), so any difference is a GPU bug,
// not rounding. Runs with the 16-bit KV cache are checked against the NumPy model with its cache
// rounded the same way (golden/kv16/<format>, made by tools/make_kv16_keys.py).
async function golden(name, kv16 = false) {
  const dir = kv16 ? `kv16/${FORMAT}/` : FORMAT === "bf16" ? "" : `${FORMAT}/`;
  const rec = await (await fetch(`${GOLDEN}/${dir}${name}.json`)).json();
  rec.case = name;
  const arr = async (k) => new Float32Array(await (await fetch(`${GOLDEN}/${rec.arrays[k].file}`)).arrayBuffer());
  rec.layersLast = await arr("layers_last");
  rec.lastLogits = await arr("last_logits");
  return rec;
}

async function main() {
  const gpu = new GPU(await initGPU());
  log(`GPU: ${gpu.info.vendor || "?"} ${gpu.info.architecture || ""}, features: ${[...gpu.features].join(", ")}`);
  const cfg = await (await fetch(`${BASE}/config.json`)).json();
  const t0 = performance.now();
  let lastShown = 0;
  const progress = (n, total) => {
    if (n - lastShown > 2e8 || n === total) { lastShown = n; log(`  loading… ${(n / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB`); }
  };
  const weights = FORMAT === "bf16"
    ? await loadSafetensors(gpu.device, BF16_URL, cfg, progress)
    : await loadQuantized(gpu.device, quantDir(FORMAT), progress);
  log(`weights (${FORMAT}) on the GPU in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  const sg = params.get("sg");
  const model = await Qwen3GPU.create(gpu, cfg, weights, { maxCtx: 1024, gpuKind: sg === null ? undefined : sg === "default" ? "" : sg });
  if (model.hasSubgroups || model.subgroupCheck) log(`subgroup kernel settings: ${model.gpuKind || "default"}`);
  if (model.subgroupCheck) {
    const f = model.subgroupCheck;
    check("subgroup kernel matches the CPU at every setting the model uses", !f.length,
      f.length ? `wrong at ${f.map((s) => s.error ? `(the check itself failed: ${s.error})` : `N ${s.N} K ${s.K} ${s.fmt}${s.norm ? " norm" : ""}${s.add ? " add" : ""}${s.gateUp ? " gate+up" : ""} rows/subgroup ${s.RPS}`).join("; ")}; the model fell back to the workgroup kernels` : "");
  }
  if (model.attnCheck) {
    const f = model.attnCheck;
    check("one-dispatch attention matches the CPU, both cache formats", !f.length,
      f.length ? `wrong at ${f.map((s) => s.error ? `(the check itself failed: ${s.error})` : `position ${s.pos}${s.KV16 ? ", 16-bit cache" : ""} (${s.worst.toExponential(1)})`).join("; ")}; the model fell back to the split attention` : "");
  }
  const cases = await Promise.all(CASES.map((c) => golden(c)));
  const cases16 = await Promise.all(CASES.map((c) => golden(c, true)));

  // With a 16-bit cache the layers get a looser bound. Rounding to 16 bits is a step: the GPU and
  // NumPy agree to ~1e-5 in float32, but now and then a number sits right at a rounding boundary
  // and lands on the neighbouring 16-bit value, and those one-step differences compound over 28
  // layers. The scores and the greedy tokens are still held to the usual standard.
  const tol = { layer: 1e-3, layer16: 3e-3, logits: 1e-3 };
  const best = model.hasSubgroups ? "subgroup" : "fast";
  // Every setup but the last two runs the prompt one position at a time, so the prompt goes
  // through that setup's own kernels. The last two use the batched prefill (matrix × matrix).
  const one = { batchPrefill: false };
  const setups = [
    { name: "naive, unfused", opts: { matvec: "naive", fused: false, kv16: false, ...one } },
    { name: "fast, unfused", opts: { matvec: "fast", fused: false, kv16: false, ...one } },
    { name: "fast, fused", opts: { matvec: "fast", fused: true, kv16: false, ...one } },
    ...(model.hasSubgroups ? [
      { name: "subgroup, unfused", opts: { matvec: "subgroup", fused: false, kv16: false, ...one } },
      { name: "subgroup, fused", opts: { matvec: "subgroup", fused: true, kv16: false, ...one } },
    ] : []),
    { name: "fast, unfused, 16-bit KV", opts: { matvec: "fast", fused: false, kv16: true, ...one } },
    { name: `${best}, fused, 16-bit KV`, opts: { matvec: best, fused: true, kv16: true, ...one } },
    // The fused setups above use the one-dispatch attention (every prompt here is short); these
    // two keep the chunked attention that longer conversations use under test as well.
    { name: `${best}, fused, chunked attention`, opts: { matvec: best, fused: true, kv16: false, shortAttn: false, ...one } },
    { name: `${best}, fused, chunked attention, 16-bit KV`, opts: { matvec: best, fused: true, kv16: true, shortAttn: false, ...one } },
    ...(model.hasSubgroups ? [
      { name: "batched prefill", opts: { matvec: best, fused: true, kv16: false, batchPrefill: true } },
      { name: "batched prefill, 16-bit KV", opts: { matvec: best, fused: true, kv16: true, batchPrefill: true } },
    ] : []),
  ];

  for (const setup of setups) {
    log(`\n— ${setup.name} —`);
    for (const g of setup.opts.kv16 ? cases16 : cases) {
      model.setOptions({ shortAttn: true, ...setup.opts, gpuLoop: true, kvCache: true });
      const { layers, logits } = await model.debugPrefill(g.prompt_ids);
      const { L, H } = model.d;
      let worst = 0;
      for (let l = 0; l < L; l++) {
        worst = Math.max(worst, relErr(layers.subarray(l * H, (l + 1) * H), g.layersLast.subarray(l * H, (l + 1) * H)));
      }
      const le = relErr(logits, g.lastLogits);
      const top = argmax(logits);
      let note = "";
      if (setup.opts.kv16) {
        // How far the same run is from the 32-bit cache's answer: the 16-bit answer key should be
        // much closer, which shows the GPU rounds the cache the same way NumPy does.
        const g32 = cases.find((c) => c.case === g.case);
        let w32 = 0;
        for (let l = 0; l < L; l++) w32 = Math.max(w32, relErr(layers.subarray(l * H, (l + 1) * H), g32.layersLast.subarray(l * H, (l + 1) * H)));
        note = ` (against the 32-bit cache's answer: ${w32.toExponential(1)})`;
        // The sharp test: after the first layer, before differences can compound, the run must
        // be closer to the 16-bit answer key than to the 32-bit one. Usually it is ~1e-6 against
        // ~6e-5. A value that rounds the other way in the first layer's cache can cost up to
        // ~4e-5, while a cache stored in the wrong format would flip which key is closer.
        const first = relErr(layers.subarray(0, H), g.layersLast.subarray(0, H));
        const first32 = relErr(layers.subarray(0, H), g32.layersLast.subarray(0, H));
        check(`${setup.name} / ${g.case}: first layer`, first < 1e-4 && first < first32,
          `relative error ${first.toExponential(1)} (against the 32-bit cache's answer: ${first32.toExponential(1)})`);
      }
      check(`${setup.name} / ${g.case}: 28 layers`, worst < (setup.opts.kv16 ? tol.layer16 : tol.layer), `worst relative error ${worst.toExponential(1)}${note}`);
      check(`${setup.name} / ${g.case}: scores`, le < tol.logits && top === g.top5_ids.at(-1)[0], `relative error ${le.toExponential(1)}, top token ${top}`);

      const want = g.greedy_ids.filter((t) => !EOS.includes(t));
      const got = [];
      for await (const t of model.generate(g.prompt_ids, { maxNewTokens: g.greedy_ids.length })) got.push(t.id);
      let same = 0;
      while (same < want.length && got[same] === want[same]) same++;
      check(`${setup.name} / ${g.case}: greedy tokens`, same === want.length && got.length === want.length, `${same}/${want.length} match`);
    }
  }

  if (model.hasSubgroups) {
    log("\n— batched prefill across batches —");
    // 600 positions: two full batches of 256 and a partial one. No answer key covers a prompt
    // this long, so the reference is the one-position-at-a-time path tested above. For it, the
    // one-dispatch attention hands over to the chunked one at position 300 instead of 1,024, so
    // the two kernels also have to agree on a cache the other one wrote.
    const base = cases.find((c) => c.case === "chat_long").prompt_ids;
    const ids = Array.from({ length: 600 }, (_, i) => base[i % base.length]);
    for (const kv16 of [false, true]) {
      const tag = kv16 ? "16-bit KV" : "32-bit KV";
      model.setOptions({ matvec: best, fused: true, kv16, batchPrefill: false, shortAttn: true });
      model.shortMax = 300;
      const serial = await model.debugPrefill(ids);
      const wantIds = [];
      for await (const t of model.generate(ids, { maxNewTokens: 8 })) wantIds.push(t.id);
      model.shortMax = SHORT_MAX;
      model.setOptions({ batchPrefill: true });
      const batched = await model.debugPrefill(ids);
      const gotIds = [];
      for await (const t of model.generate(ids, { maxNewTokens: 8 })) gotIds.push(t.id);
      const { L, H } = model.d;
      let worst = 0;
      for (let l = 0; l < L; l++) {
        worst = Math.max(worst, relErr(batched.layers.subarray(l * H, (l + 1) * H), serial.layers.subarray(l * H, (l + 1) * H)));
      }
      const le = relErr(batched.logits, serial.logits);
      // With a 32-bit cache the two paths differ only by float32 rounding (~1e-5). With a 16-bit
      // cache that tiny difference now and then tips a cached number to the neighbouring 16-bit
      // value, and over 600 positions × 28 layers those steps add up, so both bounds are looser.
      const bound = kv16 ? tol.layer16 : tol.layer;
      check(`600-token prompt, ${tag}: 28 layers`, worst < bound, `worst relative error ${worst.toExponential(1)} against one position at a time`);
      check(`600-token prompt, ${tag}: scores`, le < bound && argmax(batched.logits) === argmax(serial.logits), `relative error ${le.toExponential(1)}`);
      check(`600-token prompt, ${tag}: greedy tokens`, JSON.stringify(gotIds) === JSON.stringify(wantIds), `${gotIds.length} tokens`);
    }
  }

  {
    log("\n— generation modes —");
    const g = cases.find((c) => c.case === "raw_fox");
    const want = g.greedy_ids.filter((t) => !EOS.includes(t)).slice(0, 12);
    for (const [name, opts] of [["wait for every token", { gpuLoop: false, kvCache: true }],
                                ["no KV cache", { gpuLoop: false, kvCache: false }]]) {
      model.setOptions({ matvec: best, fused: true, kv16: false, batchPrefill: false, shortAttn: true, ...opts });
      const got = [];
      for await (const t of model.generate(g.prompt_ids, { maxNewTokens: want.length })) got.push(t.id);
      check(`${name}: same tokens`, JSON.stringify(got) === JSON.stringify(want), `${got.length} tokens`);
    }
  }

  const failed = results.checks.filter((c) => !c.ok).length;
  log(`\n${failed ? `${failed} check(s) failed` : `all ${results.checks.length} checks pass`}`, failed ? "fail" : "pass");
  results.done = true;
}

main().catch((e) => {
  log(`ERROR: ${e.stack || e}`, "fail");
  results.error = String(e.stack || e);
  results.done = true;
});

// Subgroup kernel check: no model needed, a few seconds.
//
// 1. How the GPU groups threads: for each workgroup size, every thread records its
//    subgroup_invocation_id, subgroup_size, how many threads its subgroupAdd saw, and the lowest
//    local_invocation_index in its subgroup. The subgroup matrix kernel assumes subgroups are the
//    aligned blocks of 32 consecutive threads (lane = index % 32); this shows whether that holds.
//    Then whether the lanes come back together after a branch only one lane takes: the subgroup
//    matrix kernel used to end with subgroupAdd, then `if (lane == r) store`, then the next
//    subgroupAdd, and on NVIDIA under Direct3D 12 that next sum missed lanes.
// 2. The subgroup matrix × vector kernel (kernels.js matvecSG), in every format, variant and
//    (rows per subgroup, threads per workgroup) setting, on random data, against the CPU.
//
// Results end up in window.__sgcheck.

import { GPU, initGPU } from "./engine/gpu.js";
import { checkMatvecSG, rng } from "./engine/selftest.js";

const out = document.getElementById("log");
const R = { done: false, mapping: [], rejoin: [], matvec: [] };
window.__sgcheck = R;
const log = (s, cls) => {
  const line = document.createElement("span");
  if (cls) line.className = cls;
  line.textContent = s + "\n";
  out.appendChild(line);
};

async function mappingTest(gpu) {
  log("1. How threads are grouped into subgroups");
  const info = gpu.info || {};
  log(`   adapter: ${info.vendor || "?"} ${info.architecture || ""}; subgroup sizes from adapter.info: ${info.subgroupMinSize ?? "–"}–${info.subgroupMaxSize ?? "–"}`);
  for (const T of [32, 64, 128, 256]) {
    const WGS = 4;
    const code = /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> o: array<vec4<u32>>;
@compute @workgroup_size(${T})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_size) sgs: u32) {
  let seen = subgroupAdd(1u);
  let lowest = subgroupMin(li);
  o[wid.x * ${T}u + li] = vec4<u32>(lane, sgs, seen, lowest);
}`;
    const pipe = await gpu.pipeline(`sgmap:${T}`, code);
    const buf = gpu.buffer(WGS * T * 16);
    const enc = gpu.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, gpu.bindGroup(pipe, [buf]));
    pass.dispatchWorkgroups(WGS);
    pass.end();
    gpu.device.queue.submit([enc.finish()]);
    const v = await gpu.read(buf, WGS * T * 16, 0, Uint32Array);
    let laneOff = 0, blockOff = 0, sizes = new Set(), seens = new Set();
    const examples = [];
    for (let w = 0; w < WGS; w++) for (let li = 0; li < T; li++) {
      const [lane, sgs, seen, lowest] = v.subarray(((w * T) + li) * 4, ((w * T) + li) * 4 + 4);
      sizes.add(sgs); seens.add(seen);
      if (lane !== li % 32) laneOff++;
      if (lowest !== li - (li % 32)) blockOff++;
      if ((lane !== li % 32 || lowest !== li - (li % 32)) && examples.length < 6) examples.push(`index ${li}: lane ${lane}, subgroup starts at index ${lowest}`);
    }
    const ok = !laneOff && !blockOff && sizes.size === 1 && sizes.has(32) && seens.size === 1 && seens.has(32);
    R.mapping.push({ threads: T, ok, laneOff, blockOff, sizes: [...sizes], seen: [...seens], examples });
    log(`   ${String(T).padStart(3)} threads: subgroup size ${[...sizes].join("/")}, subgroupAdd saw ${[...seens].join("/")} threads, `
      + `lane ≠ index % 32 for ${laneOff} of ${WGS * T}, subgroup not the aligned block of 32 for ${blockOff}`, ok ? "pass" : "fail");
    for (const e of examples) log(`      ${e}`, "fail");
  }

  // Four subgroupAdd(1) in a row, each followed by a store that only lane r makes, as the matrix
  // kernel used to end; then the same with every sum before the first store, as it ends now. Every
  // sum should count all 32 lanes.
  const WGS = 4, RR = 4;
  for (const [name, sumsFirst, counts] of [["sum, store, sum, store (the old ending)", false, false], ["all sums, then the stores (the new ending)", true, true]]) {
    const sums = Array.from({ length: RR }, (_, r) => `let s${r} = subgroupAdd(1u);`);
    const stores = Array.from({ length: RR }, (_, r) => `if (lane == ${r}u) { o[wid.x * ${RR}u + ${r}u] = s${r}; }`);
    const body = sumsFirst ? [...sums, ...stores] : sums.flatMap((t, r) => [t, stores[r]]);
    const code = /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(subgroup_invocation_id) lane: u32) {
  ${body.join("\n  ")}
}`;
    const pipe = await gpu.pipeline(`sgrejoin:${sumsFirst}`, code);
    const buf = gpu.buffer(WGS * RR * 4);
    const enc = gpu.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, gpu.bindGroup(pipe, [buf]));
    pass.dispatchWorkgroups(WGS);
    pass.end();
    gpu.device.queue.submit([enc.finish()]);
    const v = [...(await gpu.read(buf, WGS * RR * 4, 0, Uint32Array))];
    const ok = v.every((t) => t === 32);
    R.rejoin.push({ name, ok, counts, seen: v });
    log(`   ${name}: the ${RR} sums saw ${v.slice(0, RR).join(", ")} lanes${ok ? "" : counts ? "" : " (expected on some GPUs; the kernel no longer ends this way)"}`,
      ok ? "pass" : counts ? "fail" : "");
  }
}

async function matvecTest(gpu) {
  log("\n2. Subgroup matrix × vector kernel against the CPU (worst error relative to the largest output)");
  const N = 256;
  const VARIANTS = [
    { name: "plain", K: 1024, opts: {} },
    { name: "norm", K: 1024, opts: { norm: true } },
    { name: "add, K 3072", K: 3072, opts: { add: true } },
    { name: "gate+up, norm", K: 1024, opts: { norm: true, gateUp: true } },
  ];
  const rand = rng(1);
  for (const fmt of [8, 4, "bf16"]) {
    for (const v of VARIANTS) {
      const row = [];
      for (const THREADS of [32, 64, 128, 256]) {
        for (const RPS of [1, 2, 4, 8]) {
          if (N % ((THREADS / 32) * RPS)) continue;
          const r = await checkMatvecSG(gpu, { N, K: v.K, fmt, ...v.opts, RPS, THREADS }, rand);
          R.matvec.push({ fmt: String(fmt), variant: v.name, THREADS, RPS, ok: r.ok, worst: r.worst, badRows: r.bad });
          row.push(`${THREADS}/${RPS} ${r.ok ? "ok" : `✗ ${r.bad} rows`}`);
        }
      }
      const allOk = R.matvec.filter((r) => r.fmt === String(fmt) && r.variant === v.name).every((r) => r.ok);
      log(`   ${String(fmt === "bf16" ? "bf16" : `${fmt}-bit`).padEnd(6)} ${v.name.padEnd(14)} (threads/rows per subgroup) ${row.join(", ")}`, allOk ? "pass" : "fail");
    }
  }
}

async function main() {
  const gpu = new GPU(await initGPU());
  R.adapter = gpu.info ? { vendor: gpu.info.vendor, architecture: gpu.info.architecture, subgroupMinSize: gpu.info.subgroupMinSize, subgroupMaxSize: gpu.info.subgroupMaxSize } : null;
  R.browser = navigator.userAgent.match(/(Chrome|Firefox|Safari)\/[\d.]+/)?.[0] || navigator.userAgent;
  if (!gpu.features.has("subgroups")) { log("This GPU or browser doesn't offer subgroups: nothing to check."); R.done = true; return; }
  await mappingTest(gpu);
  await matvecTest(gpu);
  const counted = [...R.mapping, ...R.rejoin.filter((r) => r.counts), ...R.matvec];
  const failed = counted.filter((m) => !m.ok).length;
  log(`\n${failed ? `${failed} check(s) failed` : `all ${counted.length} checks pass`}`, failed ? "fail" : "pass");
  R.done = true;
}

main().catch((e) => { log(`ERROR: ${e.stack || e}`, "fail"); R.error = String(e.stack || e); R.done = true; });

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
//    setting (threads per workgroup, rows per subgroup, subgroups per row), on random data,
//    against the CPU.
// 3. Rounding to 16 bits, as the 16-bit KV cache does: the browser's pack2x16float and the
//    engine's own f16_bits, against Float16Array (round to nearest, ties to even).
//
// Results end up in window.__sgcheck.

import { GPU, initGPU } from "./engine/gpu.js";
import { makeCase, runCase, freeCase, rng } from "./engine/selftest.js";
import { F16 } from "./engine/kernels.js";

const out = document.getElementById("log");
const R = { done: false, mapping: [], rejoin: [], matvec: [], rounding: [] };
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
  log("\n2. Subgroup matrix × vector kernel against the CPU, at every setting (threads / rows per subgroup / subgroups per row)");
  const N = 256;
  const VARIANTS = [
    { name: "plain", K: 1024, opts: {} },
    { name: "norm, K 2048", K: 2048, opts: { norm: true } },
    { name: "add, K 3072", K: 3072, opts: { add: true } },
    { name: "gate+up, norm, K 2048", K: 2048, opts: { norm: true, gateUp: true } },
  ];
  const rand = rng(1);
  for (const fmt of [8, 4, "bf16"]) {
    for (const v of VARIANTS) {
      const c = makeCase(gpu, { N, K: v.K, fmt, ...v.opts }, rand);
      const failed = [];
      let tried = 0;
      for (const THREADS of [32, 64, 96, 128, 192, 256]) {
        for (const KS of [1, 2, 3]) {
          if ((THREADS / 32) % KS || (v.K / 1024) % KS) continue;
          for (const RPS of [1, 2, 4, 8, 16]) {
            if (N % ((THREADS / 32 / KS) * RPS)) continue;
            const r = await runCase(gpu, c, { RPS, THREADS, KS });
            tried++;
            R.matvec.push({ fmt: String(fmt), variant: v.name, THREADS, RPS, KS, ok: r.ok, worst: r.worst, badRows: r.bad });
            if (!r.ok) failed.push(`${THREADS}/${RPS}/${KS} (${r.bad} rows)`);
          }
        }
      }
      freeCase(c);
      const label = `${String(fmt === "bf16" ? "bf16" : `${fmt}-bit`).padEnd(6)} ${v.name.padEnd(22)}`;
      log(`   ${label} ${tried - failed.length} of ${tried} settings ok${failed.length ? `; wrong at ${failed.join(", ")}` : ""}`, failed.length ? "fail" : "pass");
    }
  }
}

async function roundingTest(gpu) {
  log("\n3. Rounding 32-bit numbers to 16 bits (for the 16-bit KV cache), against round to nearest, ties to even");
  if (typeof Float16Array === "undefined") { log("   this browser has no Float16Array to compare with: skipped"); return; }
  // Test numbers as f32 bit patterns: random ones across the 16-bit range and a little beyond,
  // exact ties (halfway between two 16-bit values) among the normal and the subnormal numbers,
  // and the edges.
  const rand = rng(3), bits = [];
  const ri = (n) => Math.floor(rand() * n);
  for (let i = 0; i < 32768; i++) bits.push(((ri(2) << 31) | ((100 + ri(46)) << 23) | ri(1 << 23)) >>> 0);
  for (let i = 0; i < 16384; i++) bits.push(((ri(2) << 31) | ((113 + ri(30)) << 23) | (ri(1 << 23) & ~0x1fff) | 0x1000) >>> 0);
  for (let i = 0; i < 4096; i++) {
    const e = 102 + ri(11), sh = 126 - e;
    bits.push(((ri(2) << 31) | (e << 23) | (((ri(1 << 23) >> sh) << sh) & 0x7fffff) | ((1 << (sh - 1)) & 0x7fffff)) >>> 0); // at sh 24 the implicit bit is the half
  }
  bits.push(0x477fe000, 0x477fefff, 0x477ff000, 0x38800000, 0x33800000, 0x33000000, 0x33400000, 0x7f800000, 0x80000000, 0);
  const n = bits.length;
  const xs = new Uint32Array(bits);
  const ties = new Set();
  for (let i = 32768; i < 32768 + 16384 + 4096; i++) ties.add(i);

  // The CPU's answer.
  const f32 = new Float32Array(xs.buffer), h = new Float16Array(1), hb = new Uint16Array(h.buffer);
  const want = new Uint32Array(n);
  for (let i = 0; i < n; i++) { h[0] = f32[i]; want[i] = hb[0]; }

  const code = /* wgsl */ `
${F16}
@group(0) @binding(0) var<storage, read> xin: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= ${n}u) { return; }
  let x = bitcast<f32>(xin[i]);
  o[2u * i] = pack2x16float(vec2<f32>(x, 0.0)) & 0xffffu;
  o[2u * i + 1u] = f16_bits(x);
}`;
  const pipe = await gpu.pipeline("sgcheck:round", code);
  const xb = gpu.buffer(n * 4); gpu.write(xb, xs);
  const ob = gpu.buffer(n * 8);
  const enc = gpu.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, gpu.bindGroup(pipe, [xb, ob]));
  pass.dispatchWorkgroups(Math.ceil(n / 64));
  pass.end();
  gpu.device.queue.submit([enc.finish()]);
  const o = await gpu.read(ob, n * 8, 0, Uint32Array);
  [xb, ob].forEach((b) => b.destroy());

  for (const [name, k, counts] of [["the browser's pack2x16float", 0, false], ["the engine's f16_bits", 1, true]]) {
    let off = 0, offTies = 0, down = 0, up = 0;
    const examples = [];
    for (let i = 0; i < n; i++) {
      const got = o[2 * i + k];
      if (got === want[i]) continue;
      off++;
      if (ties.has(i)) offTies++;
      if ((got & 0x7fff) < (want[i] & 0x7fff)) down++; else up++;
      if (examples.length < 4) examples.push(`0x${xs[i].toString(16).padStart(8, "0")} (${f32[i]}): got 0x${got.toString(16)}, want 0x${want[i].toString(16)}`);
    }
    const ok = off === 0;
    R.rounding.push({ name, ok, counts, tested: n, off, offTies, towardZero: down, awayFromZero: up, examples });
    log(`   ${name}: ${off} of ${n} differ${off ? ` (${offTies} of them exact ties; ${down} rounded toward zero, ${up} away from it)` : ""}`,
      ok ? "pass" : counts ? "fail" : "");
    for (const e of examples) log(`      ${e}`, counts ? "fail" : "");
  }
}

async function main() {
  const gpu = new GPU(await initGPU());
  R.adapter = gpu.info ? { vendor: gpu.info.vendor, architecture: gpu.info.architecture, subgroupMinSize: gpu.info.subgroupMinSize, subgroupMaxSize: gpu.info.subgroupMaxSize } : null;
  R.browser = navigator.userAgent.match(/(Chrome|Firefox|Safari)\/[\d.]+/)?.[0] || navigator.userAgent;
  if (!gpu.features.has("subgroups")) { log("This GPU or browser doesn't offer subgroups: nothing to check."); R.done = true; return; }
  await mappingTest(gpu);
  await matvecTest(gpu);
  await roundingTest(gpu);
  const counted = [...R.mapping, ...R.rejoin.filter((r) => r.counts), ...R.matvec, ...R.rounding.filter((r) => r.counts)];
  const failed = counted.filter((m) => !m.ok).length;
  log(`\n${failed ? `${failed} check(s) failed` : `all ${counted.length} checks pass`}`, failed ? "fail" : "pass");
  R.done = true;
}

main().catch((e) => { log(`ERROR: ${e.stack || e}`, "fail"); R.error = String(e.stack || e); R.done = true; });

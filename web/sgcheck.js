// Subgroup kernel check: no model needed, a few seconds.
//
// 1. How the GPU groups threads: for each workgroup size, every thread records its
//    subgroup_invocation_id, subgroup_size, how many threads its subgroupAdd saw, and the lowest
//    local_invocation_index in its subgroup. The subgroup matrix kernel assumes subgroups are the
//    aligned blocks of 32 consecutive threads (lane = index % 32); this shows whether that holds.
// 2. The subgroup matrix × vector kernel (kernels.js matvecSG), in every format, variant and
//    (rows per subgroup, threads per workgroup) setting, on random data, against the CPU.
//
// Results end up in window.__sgcheck.

import { GPU, initGPU } from "./engine/gpu.js";
import * as K from "./engine/kernels.js";

const out = document.getElementById("log");
const R = { done: false, mapping: [], matvec: [] };
window.__sgcheck = R;
const log = (s, cls) => {
  const line = document.createElement("span");
  if (cls) line.className = cls;
  line.textContent = s + "\n";
  out.appendChild(line);
};

// Exact 16-bit values: random bit patterns are generated first and decoded for the CPU reference,
// so the GPU and the CPU start from identical numbers.
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const fromBF16 = (h) => { ub[0] = h << 16; return fb[0]; };
const toBF16 = (x) => { fb[0] = x; return ub[0] >>> 16; }; // truncate; the decoded value is what counts
const fromF16 = (h) => {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  return s * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
};
const rand = () => Math.random() * 2 - 1;

// A random matrix of `rows` × `cols` in the given format, as the GPU buffers and as float64 for the CPU.
function makeMatrix(rows, cols, fmt) {
  const ref = new Float64Array(rows * cols);
  if (fmt === "bf16") {
    const h = new Uint16Array(rows * cols);
    for (let i = 0; i < h.length; i++) { h[i] = toBF16(rand() * 0.1); ref[i] = fromBF16(h[i]); }
    return { W: h, S: null, ref };
  }
  const groups = (rows * cols) / 32;
  const sc = new Uint16Array(groups + (groups & 1));
  for (let g = 0; g < groups; g++) sc[g] = ((10 + Math.floor(Math.random() * 4)) << 10) | Math.floor(Math.random() * 1024);
  if (fmt === 8) {
    const q = new Int8Array(rows * cols);
    for (let i = 0; i < q.length; i++) { q[i] = Math.floor(Math.random() * 255) - 127; ref[i] = q[i] * fromF16(sc[i >> 5]); }
    return { W: q, S: sc, ref };
  }
  // 4-bit: eight weights per u32, weight e of the eight at bits 4e, stored as (w + 8).
  const words = new Uint32Array((rows * cols) / 8);
  for (let i = 0; i < rows * cols; i++) {
    const w = Math.floor(Math.random() * 16) - 8;
    words[i >> 3] |= (w + 8) << (4 * (i & 7));
    ref[i] = w * fromF16(sc[i >> 5]);
  }
  return { W: words, S: sc, ref };
}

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
  const S = GPUBufferUsage.STORAGE;
  for (const fmt of [8, 4, "bf16"]) {
    for (const v of VARIANTS) {
      const Kd = v.K, rows = v.opts.gateUp ? 2 * N : N;
      const M = makeMatrix(rows, Kd, fmt);
      const x = Float32Array.from({ length: Kd }, rand);
      const nwBits = Uint16Array.from({ length: Kd }, () => toBF16(0.5 + Math.random()));
      const nw = Float64Array.from(nwBits, fromBF16);
      const y0 = Float32Array.from({ length: N }, rand);
      // CPU reference in float64.
      let inv = 1;
      if (v.opts.norm) inv = 1 / Math.sqrt(x.reduce((a, t) => a + t * t, 0) / Kd + 1e-6);
      const xs = Float64Array.from(x, (t, k) => (v.opts.norm ? t * nw[k] : t));
      const dot = (r) => { let s = 0; for (let k = 0; k < Kd; k++) s += M.ref[r * Kd + k] * xs[k]; return s * inv; };
      const ref = new Float64Array(N);
      for (let n = 0; n < N; n++) {
        if (v.opts.gateUp) { const g = dot(n), u = dot(n + N); ref[n] = (g / (1 + Math.exp(-g))) * u; }
        else ref[n] = (v.opts.add ? y0[n] : 0) + dot(n);
      }
      const maxRef = ref.reduce((a, t) => Math.max(a, Math.abs(t)), 0);
      // GPU buffers.
      const Wb = gpu.buffer(M.W.byteLength, S); gpu.write(Wb, M.W);
      const Sb = M.S ? gpu.buffer(M.S.byteLength, S) : null; if (Sb) gpu.write(Sb, M.S);
      const xb = gpu.buffer(Kd * 4, S); gpu.write(xb, x);
      const yb = gpu.buffer(N * 4, S);
      const nwb = gpu.buffer(Kd * 2, S); gpu.write(nwb, nwBits);
      const row = [];
      for (const THREADS of [32, 64, 128, 256]) {
        for (const RPS of [1, 2, 4, 8]) {
          const perWG = (THREADS / 32) * RPS;
          if (N % perWG) continue;
          const code = K.matvecSG({ N, K: Kd, fmt, ...v.opts, RPS, THREADS });
          const pipe = await gpu.pipeline(`sgcheck:${fmt}:${v.name}:${RPS}:${THREADS}`, code);
          gpu.write(yb, v.opts.add ? y0 : new Float32Array(N));
          const enc = gpu.device.createCommandEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(pipe);
          pass.setBindGroup(0, gpu.bindGroup(pipe, [Wb, ...(Sb ? [Sb] : []), xb, yb, ...(v.opts.norm ? [nwb] : [])]));
          pass.dispatchWorkgroups(N / perWG);
          pass.end();
          gpu.device.queue.submit([enc.finish()]);
          const y = await gpu.read(yb, N * 4);
          let worst = 0, bad = 0;
          for (let n = 0; n < N; n++) {
            const e = Math.abs(y[n] - ref[n]) / maxRef;
            worst = Math.max(worst, e || (Number.isNaN(y[n]) ? Infinity : 0));
            if (!(e < 1e-3)) bad++;
          }
          const ok = worst < 1e-3;
          R.matvec.push({ fmt: String(fmt), variant: v.name, THREADS, RPS, ok, worst, badRows: bad });
          row.push(`${THREADS}/${RPS} ${ok ? "ok" : `✗ ${bad} rows`}`);
        }
      }
      const allOk = R.matvec.filter((r) => r.fmt === String(fmt) && r.variant === v.name).every((r) => r.ok);
      log(`   ${String(fmt === "bf16" ? "bf16" : `${fmt}-bit`).padEnd(6)} ${v.name.padEnd(14)} (threads/rows per subgroup) ${row.join(", ")}`, allOk ? "pass" : "fail");
      [Wb, Sb, xb, yb, nwb].forEach((b) => b?.destroy());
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
  const failed = R.mapping.filter((m) => !m.ok).length + R.matvec.filter((m) => !m.ok).length;
  log(`\n${failed ? `${failed} check(s) failed` : `all ${R.mapping.length + R.matvec.length} checks pass`}`, failed ? "fail" : "pass");
  R.done = true;
}

main().catch((e) => { log(`ERROR: ${e.stack || e}`, "fail"); R.error = String(e.stack || e); R.done = true; });

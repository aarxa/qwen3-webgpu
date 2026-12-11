// Checking the subgroup matrix × vector kernel (kernels.js matvecSG) against the CPU.
//
// GPUs and their drivers don't all run subgroup code the same way (see the note in matvecSG), and
// a kernel that is subtly wrong doesn't crash: it prints gibberish. So when a model loads, it runs
// the kernel once at every setting it is about to use, on random numbers, and keeps it only if
// every answer matches the CPU's. web/sgcheck.html runs the same comparison over all settings.

import * as K from "./kernels.js";

// Seeded random numbers in [0, 1) (mulberry32), so a failure can be reproduced.
export function rng(seed = 1) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Exact 16-bit values: random bit patterns come first and are decoded for the CPU, so the GPU and
// the CPU start from identical numbers.
const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
const fromBF16 = (h) => { ub[0] = h << 16; return fb[0]; };
const toBF16 = (x) => { fb[0] = x; return ub[0] >>> 16; }; // truncates; the decoded value is what counts
const fromF16 = (h) => {
  const e = (h >> 10) & 31, m = h & 1023, s = h & 0x8000 ? -1 : 1;
  return s * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
};

// A random rows × cols matrix in the model's layout for `fmt` (8, 4 or "bf16"): the GPU buffers,
// and the same numbers as float64 for the CPU.
function makeMatrix(rows, cols, fmt, rand) {
  const ref = new Float64Array(rows * cols);
  if (fmt === "bf16") {
    const h = new Uint16Array(rows * cols);
    for (let i = 0; i < h.length; i++) { h[i] = toBF16((rand() * 2 - 1) * 0.1); ref[i] = fromBF16(h[i]); }
    return { W: h, S: null, ref };
  }
  // One f16 scale per 32 weights, two to a u32.
  const groups = (rows * cols) / 32;
  const sc = new Uint16Array(groups + (groups & 1));
  for (let g = 0; g < groups; g++) sc[g] = ((10 + Math.floor(rand() * 4)) << 10) | Math.floor(rand() * 1024);
  if (fmt === 8) {
    const q = new Int8Array(rows * cols);
    for (let i = 0; i < q.length; i++) { q[i] = Math.floor(rand() * 255) - 127; ref[i] = q[i] * fromF16(sc[i >> 5]); }
    return { W: q, S: sc, ref };
  }
  // 4-bit: eight weights per u32, weight e of the eight at bits 4e, stored as (w + 8).
  const words = new Uint32Array((rows * cols) / 8);
  for (let i = 0; i < rows * cols; i++) {
    const w = Math.floor(rand() * 16) - 8;
    words[i >> 3] |= (w + 8) << (4 * (i & 7));
    ref[i] = w * fromF16(sc[i >> 5]);
  }
  return { W: words, S: sc, ref };
}

// A random matrix-vector problem for matvecSG (`shape`: { N, K, fmt, norm, add, gateUp, eps }),
// its GPU buffers, and the CPU's answer in float64. runCase runs it at one setting.
export function makeCase(gpu, shape, rand = rng()) {
  const { N, K: Kd, fmt, norm = false, add = false, gateUp = false, eps = 1e-6 } = shape;
  const M = makeMatrix(gateUp ? 2 * N : N, Kd, fmt, rand);
  const x = Float32Array.from({ length: Kd }, () => rand() * 2 - 1);
  const nwBits = Uint16Array.from({ length: Kd }, () => toBF16(0.5 + rand()));
  const y0 = Float32Array.from({ length: N }, () => rand() * 2 - 1);

  const nw = Float64Array.from(nwBits, fromBF16);
  const inv = norm ? 1 / Math.sqrt(x.reduce((a, t) => a + t * t, 0) / Kd + eps) : 1;
  const xs = Float64Array.from(x, (t, k) => (norm ? t * nw[k] : t));
  const dot = (r) => { let s = 0; for (let k = 0; k < Kd; k++) s += M.ref[r * Kd + k] * xs[k]; return s * inv; };
  const ref = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    if (gateUp) { const g = dot(n), u = dot(n + N); ref[n] = (g / (1 + Math.exp(-g))) * u; }
    else ref[n] = (add ? y0[n] : 0) + dot(n);
  }

  const S = GPUBufferUsage.STORAGE;
  const Wb = gpu.buffer(M.W.byteLength, S); gpu.write(Wb, M.W);
  const Sb = M.S ? gpu.buffer(M.S.byteLength, S) : null; if (Sb) gpu.write(Sb, M.S);
  const xb = gpu.buffer(Kd * 4, S); gpu.write(xb, x);
  const yb = gpu.buffer(N * 4, S);
  const nwb = norm ? gpu.buffer(Kd * 2, S) : null; if (nwb) gpu.write(nwb, nwBits);
  return {
    shape: { N, K: Kd, fmt, norm, add, gateUp, eps }, y0, ref,
    maxRef: ref.reduce((a, t) => Math.max(a, Math.abs(t)), 0), buffers: [Wb, Sb, xb, yb, nwb],
  };
}
export const freeCase = (c) => c.buffers.forEach((b) => b?.destroy());

// Run matvecSG on `c` with { RPS, THREADS, KS }. Returns the worst error relative to the largest
// output, and how many of the N outputs are off by more than TOL of it.
export const TOL = 1e-3;
export async function runCase(gpu, c, { RPS, THREADS, KS = 1 }) {
  const { N, K: Kd, fmt, norm, add, gateUp, eps } = c.shape;
  const [Wb, Sb, xb, yb, nwb] = c.buffers;
  gpu.write(yb, add ? c.y0 : new Float32Array(N));
  const code = K.matvecSG({ N, K: Kd, fmt, norm, add, gateUp, eps, RPS, THREADS, KS });
  const pipe = await gpu.pipeline(`check:${fmt}:${N}:${Kd}:${norm}:${add}:${gateUp}:${RPS}:${THREADS}:${KS}`, code);
  const enc = gpu.device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, gpu.bindGroup(pipe, [Wb, ...(Sb ? [Sb] : []), xb, yb, ...(nwb ? [nwb] : [])]));
  pass.dispatchWorkgroups(N / ((THREADS / 32 / KS) * RPS));
  pass.end();
  gpu.device.queue.submit([enc.finish()]);
  const y = await gpu.read(yb, N * 4);
  let worst = 0, bad = 0;
  for (let n = 0; n < N; n++) {
    const e = Number.isFinite(y[n]) ? Math.abs(y[n] - c.ref[n]) / c.maxRef : Infinity;
    worst = Math.max(worst, e);
    if (!(e < TOL)) bad++;
  }
  return { ok: worst < TOL, worst, bad };
}

// One problem at one setting: `spec` is a shape plus { RPS, THREADS, KS }.
export async function checkMatvecSG(gpu, spec, rand = rng()) {
  const c = makeCase(gpu, spec, rand);
  try { return await runCase(gpu, c, spec); } finally { freeCase(c); }
}

// The load-time check. `shapes`: the model's subgroup kernels as { N, K, fmt, norm, add, gateUp,
// eps }. Each runs with the settings it gets at its real size on this kind of GPU (`kind`, see
// kernels.js sgKind), on 256 rows (a multiple of every workgroup's row count) and its real K.
// Returns the settings that failed.
export async function subgroupMatvecFailures(gpu, shapes, kind = "") {
  const rand = rng(2026);
  const done = new Set(), failed = [];
  for (const s of shapes) {
    const { RPS, THREADS, KS } = K.sgConfig(s.N, s.fmt, s.gateUp, kind);
    const spec = { ...s, N: 256, RPS, THREADS, KS };
    const key = JSON.stringify(spec);
    if (done.has(key)) continue;
    done.add(key);
    const r = await checkMatvecSG(gpu, spec, rand);
    if (!r.ok) failed.push({ ...spec, worst: r.worst, bad: r.bad });
  }
  return failed;
}

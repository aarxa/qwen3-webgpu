// Autotuning the subgroup matrix kernel: try each setting (threads per workgroup, rows per
// subgroup, subgroups per row) for each matrix shape and report the memory bandwidth each one
// reaches, the best, and the one this GPU gets now (kernels.js sgConfig).

import { GPU, initGPU } from "./engine/gpu.js";
import * as K from "./engine/kernels.js";

const params = new URLSearchParams(location.search);
const FORMAT = params.get("format") || "q8";
const fmt = FORMAT === "bf16" ? "bf16" : Number(FORMAT.slice(1));
const out = document.getElementById("log");
const log = (s) => { out.textContent += s + "\n"; };
const results = { done: false, format: FORMAT, browser: navigator.userAgent.match(/(Chrome|Firefox|Safari)\/[\d.]+/)?.[0] || "", rows: [], best: [] };
window.__tune = results;

const H = 1024, I = 3072, NQ = 2048, QKV = 4096, V = 151936;
const SHAPES = [
  { name: "q, k, v (norm)", N: QKV, K: H, opts: { norm: true }, copies: 28 },
  { name: "output proj (+x)", N: H, K: NQ, opts: { add: true }, copies: 28 },
  { name: "gate+up (norm, SiLU)", N: I, K: H, opts: { norm: true, gateUp: true }, copies: 28, rowsMul: 2 },
  { name: "down (+x)", N: H, K: I, opts: { add: true }, copies: 28 },
  { name: "output scores (norm)", N: V, K: H, opts: { norm: true }, copies: 1, embed: true },
];

async function main() {
  const gpu = new GPU(await initGPU());
  const { device } = gpu;
  const kind = K.sgKind(gpu.info);
  results.gpu = { vendor: gpu.info?.vendor, architecture: gpu.info?.architecture, kind };
  log(`GPU: ${gpu.info?.vendor || "?"} ${gpu.info?.architecture || ""}; settings now: ${kind || "default (tuned on the M4 Pro)"}`);
  const S = GPUBufferUsage.STORAGE;
  const wbytes = (rows, k, f) => (f === "bf16" ? rows * k * 2 : (rows * k * f) / 8);
  const sbytes = (rows, k, f) => (f === "bf16" ? 0 : (rows * k) / 16);
  const x = gpu.buffer(I * 4, S), y = gpu.buffer(V * 4, S), nw = gpu.buffer(H * 2, S);
  gpu.write(x, new Float32Array(I).map(() => Math.random() - 0.5));
  gpu.write(nw, new Uint16Array(H).fill(0x3f80));

  for (const shape of SHAPES) {
    const sfmt = shape.embed && fmt === 4 ? 8 : fmt; // the 4-bit format keeps the output table at 8 bits
    const rows = shape.N * (shape.rowsMul || 1);
    const bytes = wbytes(rows, shape.K, sfmt) + sbytes(rows, shape.K, sfmt);
    const mats = [];
    for (let c = 0; c < shape.copies; c++) {
      const W = gpu.buffer(wbytes(rows, shape.K, sfmt), S);
      const fill = new Uint32Array(Math.min(W.size / 4, 1 << 22)).map(() => (Math.random() * 2 ** 32) >>> 0);
      for (let o = 0; o < W.size; o += fill.byteLength) gpu.write(W, fill.subarray(0, Math.min(fill.length, (W.size - o) / 4)), o);
      const Sc = sfmt === "bf16" ? null : gpu.buffer(sbytes(rows, shape.K, sfmt), S);
      if (Sc) gpu.write(Sc, new Uint16Array(Sc.size / 2).fill(0x2000));
      mats.push([W, Sc]);
    }
    log(`\n${shape.name}: ${shape.N} × ${shape.K}, ${(bytes / 1e6).toFixed(2)} MB per copy`);
    const now = K.sgConfig(shape.N, sfmt, !!shape.opts.gateUp, kind, shape.K);
    const mine = [];
    for (const THREADS of [32, 64, 96, 128, 192, 256]) for (const KS of [1, 2, 3]) for (const RPS of [1, 2, 4, 8, 16]) {
      {
        const perWG = (THREADS / 32 / KS) * RPS;
        if ((THREADS / 32) % KS || (shape.K / 1024) % KS || shape.N % perWG || shape.N / perWG > 65535) continue;
        const code = K.matvecSG({ N: shape.N, K: shape.K, fmt: sfmt, ...shape.opts, RPS, THREADS, KS });
        const pipe = await gpu.pipeline(`tune:${FORMAT}:${shape.name}:${RPS}:${THREADS}:${KS}`, code);
        const bgs = mats.map(([W, Sc]) => gpu.bindGroup(pipe, [W, ...(Sc ? [Sc] : []), x, y, ...(shape.opts.norm ? [nw] : [])]));
        const groups = shape.N / perWG;
        const run = async (reps) => {
          const qs = device.createQuerySet({ type: "timestamp", count: 2 });
          const res = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
          const st = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
          pass.setPipeline(pipe);
          for (let r = 0; r < reps; r++) for (const bg of bgs) { pass.setBindGroup(0, bg); pass.dispatchWorkgroups(groups); }
          pass.end();
          enc.resolveQuerySet(qs, 0, 2, res, 0);
          enc.copyBufferToBuffer(res, 0, st, 0, 16);
          device.queue.submit([enc.finish()]);
          await st.mapAsync(GPUMapMode.READ);
          const [a, b] = new BigUint64Array(st.getMappedRange());
          st.unmap(); [qs, res, st].forEach((o) => o.destroy());
          return Number(b - a) / 1e6 / (reps * bgs.length);
        };
        await run(2);
        const ms = Math.min(await run(20), await run(20));
        const gbs = bytes / ms / 1e6;
        const isNow = RPS === now.RPS && THREADS === now.THREADS && KS === now.KS;
        const row = { shape: shape.name, RPS, THREADS, KS, us: ms * 1000, gbs, now: isNow };
        results.rows.push(row); mine.push(row);
        log(`  threads ${String(THREADS).padStart(3)}  RPS ${String(RPS).padStart(2)}  KS ${KS}  ${(ms * 1000).toFixed(1).padStart(7)} µs  ${gbs.toFixed(0).padStart(4)} GB/s${isNow ? "   ← now" : ""}`);
      }
    }
    const best = mine.reduce((a, b) => (b.gbs > a.gbs ? b : a));
    const cur = mine.find((r) => r.now);
    results.best.push({ shape: shape.name, best, now: cur });
    log(`  best: threads ${best.THREADS}, RPS ${best.RPS}, KS ${best.KS}: ${best.gbs.toFixed(0)} GB/s; now: ${cur ? `${cur.gbs.toFixed(0)} GB/s` : "?"}`);
    mats.flat().forEach((b) => b?.destroy());
  }
  results.done = true;
}
main().catch((e) => { log(`ERROR: ${e.stack || e}`); results.error = String(e); results.done = true; });

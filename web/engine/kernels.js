// Every GPU program (compute shader) the engine runs, written in WGSL.
//
// Each function returns shader source for one job, with the matrix sizes baked in as constants.
// Activations are float32. Weights stay in their stored 16-bit bf16 form (two per u32) and are
// widened to float32 inside the shader, the same `<< 16` trick as lesson 01.
//
// Shared conventions:
//   - `state` holds the position being processed. It lives on the GPU, so many tokens can be
//     queued without the CPU stepping in between.
//   - Matrices are row-major [rows, cols], one row per output, like PyTorch stores them.

import { f32 } from "./gpu.js";

const BF16 = /* wgsl */ `
fn bf16lo(u: u32) -> f32 { return bitcast<f32>(u << 16u); }
fn bf16hi(u: u32) -> f32 { return bitcast<f32>(u & 0xffff0000u); }
fn unpack8(w: vec4<u32>, half: u32) -> vec4<f32> {
  if (half == 0u) { return vec4<f32>(bf16lo(w.x), bf16hi(w.x), bf16lo(w.y), bf16hi(w.y)); }
  return vec4<f32>(bf16lo(w.z), bf16hi(w.z), bf16lo(w.w), bf16hi(w.w));
}`;

const STATE = /* wgsl */ `
struct State { pos: u32, prompt_len: u32, temperature: f32, seed: u32, min_p: f32 }`;

// The batched prefill's counterpart: the first position of the current batch, and how many it has.
const BATCH = /* wgsl */ `
struct Batch { p0: u32, T: u32 }`;

// A bf16 element i of a weight array stored as u32 pairs.
const BF16_AT = (name) => /* wgsl */ `
fn ${name}_at(i: u32) -> f32 {
  let u = ${name}[i >> 1u];
  return select(bf16lo(u), bf16hi(u), (i & 1u) == 1u);
}`;

// Sum (or max) across a workgroup through on-chip memory, halving the active threads each step.
const reduce = (arr, n, op = "+") => /* wgsl */ `
  for (var k = ${n / 2}u; k > 0u; k >>= 1u) {
    if (li < k) { ${op === "+" ? `${arr}[li] += ${arr}[li + k];` : `${arr}[li] = max(${arr}[li], ${arr}[li + k]);`} }
    workgroupBarrier();
  }`;

// ---------------------------------------------------------------------------------------------
// Embedding: copy row `token` of the table into x.

export const embed = ({ H }) => /* wgsl */ `
${STATE}
${BF16}
@group(0) @binding(0) var<storage, read> table: array<u32>;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read> state: State;
@group(0) @binding(3) var<storage, read_write> x: array<f32>;
const H2 = ${H / 2}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= H2) { return; }
  let u = table[tokens[state.pos] * H2 + i];
  x[2u * i] = bf16lo(u);
  x[2u * i + 1u] = bf16hi(u);
}`;

// ---------------------------------------------------------------------------------------------
// RMSNorm of one vector: out = x / rms(x) * weight. One workgroup of 256 threads.

export const rmsnorm = ({ N, eps }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${BF16_AT("w")}
const N = ${N}u;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var s = 0.0;
  for (var i = li; i < N; i += 256u) { let v = xin[i]; s += v * v; }
  red[li] = s;
  workgroupBarrier();
  ${reduce("red", 256)}
  let inv = 1.0 / sqrt(red[0] / f32(N) + ${f32(eps)});
  for (var i = li; i < N; i += 256u) { out[i] = xin[i] * inv * w_at(i); }
}`;

// ---------------------------------------------------------------------------------------------
// Matrix times vector, y = W·x. This is where almost all the time goes: every weight is read once
// per token, so the job is to stream weights from memory as fast as the hardware allows.

// The first try: one thread per output row. Simple, but each thread walks its own row, so
// neighbouring threads read memory far apart and the GPU can't combine their reads.
export const matvecNaive = ({ N, K }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> xin: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
const N = ${N}u;
const K2 = ${K / 2}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x;
  if (n >= N) { return; }
  let base = n * K2;
  var acc = 0.0;
  for (var j = 0u; j < K2; j++) {
    let u = W[base + j];
    acc += bf16lo(u) * xin[2u * j] + bf16hi(u) * xin[2u * j + 1u];
  }
  y[n] = acc;
}`;

// The tuned version: 64 threads share each row and read it side by side, 16 bytes (8 weights) at a
// time, so the reads combine into wide memory transactions. The input vector is copied once into
// fast on-chip memory. Options fuse neighbouring work into the same pass:
//   norm: apply RMSNorm to x first (saves a separate kernel and a trip through memory)
//   add:  add the result onto y instead of overwriting it (the residual connection)
const ROWS_PER_WG = 4;
export const matvecRowsPerWorkgroup = ROWS_PER_WG;

const stageInput = ({ K, norm, eps }) => /* wgsl */ `
  var ss = 0.0;
  for (var i = li; i < ${K / 4}u; i += 256u) {
    let v = vec4<f32>(xin[4u * i], xin[4u * i + 1u], xin[4u * i + 2u], xin[4u * i + 3u]);
    ${norm
      ? `ss += dot(v, v);
    let u0 = nw[2u * i]; let u1 = nw[2u * i + 1u];
    xs[i] = v * vec4<f32>(bf16lo(u0), bf16hi(u0), bf16lo(u1), bf16hi(u1));`
      : `xs[i] = v;`}
  }
  ${norm
    ? `red[li] = ss;
  workgroupBarrier();
  ${reduce("red", 256)}
  let inv = 1.0 / sqrt(red[0] / f32(${K}u) + ${f32(eps)});
  workgroupBarrier();`
    : `workgroupBarrier();
  let inv = 1.0;`}`;

export const matvecFast = ({ N, K, norm = false, add = false, eps = 1e-6 }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xin: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
${norm ? "@group(0) @binding(3) var<storage, read> nw: array<u32>;" : ""}
const N = ${N}u;
const K8 = ${K / 8}u;
var<workgroup> xs: array<vec4<f32>, ${K / 4}>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  ${stageInput({ K, norm, eps })}
  let lane = li % 64u;
  let n = wid.x * ${ROWS_PER_WG}u + li / 64u;
  var acc = 0.0;
  if (n < N) {
    let base = n * K8;
    for (var j = lane; j < K8; j += 64u) {
      let w = W[base + j];
      acc += dot(unpack8(w, 0u), xs[2u * j]) + dot(unpack8(w, 1u), xs[2u * j + 1u]);
    }
  }
  red[li] = acc;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (lane < k) { red[li] += red[li + k]; }
    workgroupBarrier();
  }
  if (lane == 0u && n < N) {
    let v = red[li] * inv;
    ${add ? "y[n] = y[n] + v;" : "y[n] = v;"}
  }
}`;

// Fused MLP input: RMSNorm, then the gate and up rows together, then SiLU(gate) · up.
// W holds gate_proj (rows 0..I-1) and up_proj (rows I..2I-1) stacked.
export const gateUpFused = ({ I, K, eps }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> xin: array<f32>;
@group(0) @binding(2) var<storage, read_write> act: array<f32>;
@group(0) @binding(3) var<storage, read> nw: array<u32>;
const I = ${I}u;
const K8 = ${K / 8}u;
var<workgroup> xs: array<vec4<f32>, ${K / 4}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  ${stageInput({ K, norm: true, eps })}
  let lane = li % 64u;
  let n = wid.x * ${ROWS_PER_WG}u + li / 64u;
  var ag = 0.0;
  var au = 0.0;
  let bg = n * K8;
  let bu = (n + I) * K8;
  for (var j = lane; j < K8; j += 64u) {
    let a = xs[2u * j];
    let b = xs[2u * j + 1u];
    let wg = W[bg + j];
    let wu = W[bu + j];
    ag += dot(unpack8(wg, 0u), a) + dot(unpack8(wg, 1u), b);
    au += dot(unpack8(wu, 0u), a) + dot(unpack8(wu, 1u), b);
  }
  red[li] = ag;
  red2[li] = au;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (lane < k) { red[li] += red[li + k]; red2[li] += red2[li + k]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let g = red[li] * inv;
    let u = red2[li] * inv;
    act[n] = g / (1.0 + exp(-g)) * u;
  }
}`;

// ---------------------------------------------------------------------------------------------
// Per-head RMSNorm + rotary position embedding (RoPE), see lesson 05.

// ---- Rounding to 16 bits ----
// The 16-bit cache rounds each number to the nearest 16-bit value, ties to even, the same as
// NumPy, which the 16-bit cache checks compare against. WGSL's own pack2x16float may round either
// way when a number falls between two 16-bit values, and GPUs differ (an RTX 3070 Ti under
// Direct3D 12 came out measurably off), so the kernels do the rounding themselves: the same bits
// on every GPU. web/sgcheck.html compares f16_bits with the browser's Float16Array.
export const F16 = /* wgsl */ `
fn f16_bits(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  let sign = (b >> 16u) & 0x8000u;
  let a = b & 0x7fffffffu;
  if (a > 0x7f800000u) { return sign | 0x7e00u; }                // NaN
  if (a >= 0x477ff000u) { return sign | 0x7c00u; }               // 65520 and up: infinity
  if (a >= 0x38800000u) {                                        // normal 16-bit numbers
    let m = a - 0x38000000u;                                     // exponent bias 127 -> 15
    return sign | ((m + 0xfffu + ((m >> 13u) & 1u)) >> 13u);     // drop 13 bits, ties to even
  }
  if (a < 0x33000000u) { return sign; }                          // under half the smallest: zero
  // The 16-bit subnormals, counted in steps of 2^-24 (rounding up can reach the smallest normal).
  let s = 126u - (a >> 23u);                                     // 14 to 24
  let mant = (a & 0x7fffffu) | 0x800000u;
  let q = mant >> s;
  let rem = mant & ((1u << s) - 1u);
  let half = 1u << (s - 1u);
  return sign | (q + select(0u, 1u, rem > half || (rem == half && (q & 1u) == 1u)));
}
fn pack_f16x2(v: vec2<f32>) -> u32 { return f16_bits(v.x) | (f16_bits(v.y) << 16u); }`;

// ---- How the KV cache is stored ----
// 32-bit: one f32 per number. 16-bit (KV16): two numbers packed into each u32 with
// pack_f16x2 (above), which halves the bytes attention reads per token. Kernels read the cache through
// name4(i) (four numbers; i counts in fours) and name1(i) (one number), so the attention code is
// the same for both.
const kvType = (KV16, four = false) => (KV16 ? (four ? "vec2<u32>" : "u32") : four ? "vec4<f32>" : "f32");
const kvLoad4 = (name, KV16) => (KV16
  ? `fn ${name}4(i: u32) -> vec4<f32> { let w = ${name}[i]; return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }`
  : `fn ${name}4(i: u32) -> vec4<f32> { return ${name}[i]; }`);
const kvLoad1 = (name, KV16) => (KV16
  ? `fn ${name}1(i: u32) -> f32 { let h = unpack2x16float(${name}[i >> 1u]); return select(h.x, h.y, (i & 1u) == 1u); }`
  : `fn ${name}1(i: u32) -> f32 { return ${name}[i]; }`);

const headNormRopeBody = (HD, pos = "state.pos") => /* wgsl */ `
  red[d] = v * v;
  workgroupBarrier();
  for (var k = ${HD / 2}u; k > 0u; k >>= 1u) {
    if (d < k) { red[d] += red[d + k]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sqrt(red[0] / f32(${HD}u) + EPS);
  nv[d] = v * inv * wv;
  workgroupBarrier();
  let half = ${HD / 2}u;
  let p = ${pos};
  var r: f32;
  if (d < half) {
    let c = cosT[p * half + d];
    let s = sinT[p * half + d];
    r = nv[d] * c - nv[d + half] * s;
  } else {
    let i = d - half;
    let c = cosT[p * half + i];
    let s = sinT[p * half + i];
    r = nv[d] * c + nv[i] * s;
  }`;

// Unfused version: one workgroup per head, works in place on q (or k).
export const headNormRope = ({ HD, eps }) => /* wgsl */ `
${STATE}
${BF16}
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> state: State;
@group(0) @binding(3) var<storage, read> cosT: array<f32>;
@group(0) @binding(4) var<storage, read> sinT: array<f32>;
${BF16_AT("w")}
const EPS = ${f32(eps)};
var<workgroup> red: array<f32, ${HD}>;
var<workgroup> nv: array<f32, ${HD}>;
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let base = wid.x * ${HD}u;
  let v = buf[base + d];
  let wv = w_at(d);
  ${headNormRopeBody(HD)}
  buf[base + d] = r;
}`;

// Unfused: copy this token's k and v into the KV cache at its position.
export const kvStore = ({ NQ, KVW, KV16 = false }) => /* wgsl */ `
${STATE}
${KV16 ? F16 : ""}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> state: State;
@group(0) @binding(2) var<storage, read_write> kc: array<${kvType(KV16)}>;
@group(0) @binding(3) var<storage, read_write> vc: array<${kvType(KV16)}>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  let p = state.pos;${KV16 ? `
  // Each thread packs two neighbouring numbers into one u32.
  if (i >= ${KVW / 2}u) { return; }
  let a = ${NQ}u + 2u * i;
  kc[p * ${KVW / 2}u + i] = pack_f16x2(vec2<f32>(qkv[a], qkv[a + 1u]));
  vc[p * ${KVW / 2}u + i] = pack_f16x2(vec2<f32>(qkv[a + ${KVW}u], qkv[a + ${KVW + 1}u]));` : `
  if (i >= ${KVW}u) { return; }
  kc[p * ${KVW}u + i] = qkv[${NQ}u + i];
  vc[p * ${KVW}u + i] = qkv[${NQ + KVW}u + i];`}
}`;

// Fused: q heads normalized and rotated in place, k heads normalized, rotated and written straight
// into the cache, v heads copied into the cache. One dispatch instead of three.
// ROWS: the batched prefill's version. Workgroup (head, t) handles row t of a batch of positions.
export const qkNormRopeStore = ({ NH, NKV, HD, eps, KV16 = false, ROWS = false }) => {
  const POS = ROWS ? "(batch.p0 + wid.y)" : "state.pos";
  return /* wgsl */ `
${ROWS ? BATCH : STATE}
${BF16}
${KV16 ? F16 : ""}
@group(0) @binding(0) var<storage, read_write> qkv: array<f32>;
${ROWS ? "@group(0) @binding(1) var<storage, read> batch: Batch;" : "@group(0) @binding(1) var<storage, read> state: State;"}
@group(0) @binding(2) var<storage, read> qn: array<u32>;
@group(0) @binding(3) var<storage, read> kn: array<u32>;
@group(0) @binding(4) var<storage, read> cosT: array<f32>;
@group(0) @binding(5) var<storage, read> sinT: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<${kvType(KV16)}>;
@group(0) @binding(7) var<storage, read_write> vc: array<${kvType(KV16)}>;
${BF16_AT("qn")}
${BF16_AT("kn")}
const EPS = ${f32(eps)};
const NQ = ${NH * HD}u;
const KVW = ${NKV * HD}u;
var<workgroup> red: array<f32, ${HD}>;
var<workgroup> nv: array<f32, ${HD}>;${KV16 ? `
var<workgroup> kp: array<f32, ${HD}>;` : ""}
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let g = wid.x;${ROWS ? `
  if (wid.y >= batch.T) { return; }
  let rb = wid.y * (NQ + 2u * KVW); // this position's row of q, k, v` : `
  let rb = 0u;`}
  if (g >= ${NH + NKV}u) {
    let j = g - ${NH + NKV}u;${KV16 ? `
    if (d < ${HD / 2}u) {
      let a = rb + NQ + KVW + j * ${HD}u + 2u * d;
      vc[(${POS} * KVW + j * ${HD}u) / 2u + d] = pack_f16x2(vec2<f32>(qkv[a], qkv[a + 1u]));
    }` : `
    vc[${POS} * KVW + j * ${HD}u + d] = qkv[rb + NQ + KVW + j * ${HD}u + d];`}
    return;
  }
  let isq = g < ${NH}u;
  let base = rb + select(NQ + (g - ${NH}u) * ${HD}u, g * ${HD}u, isq);
  let v = qkv[base + d];
  let wv = select(kn_at(d), qn_at(d), isq);
  ${headNormRopeBody(HD, POS)}
  if (isq) {
    qkv[base + d] = r;
  } else {${KV16 ? `
    // Pair up neighbouring numbers through workgroup memory, then pack each pair.
    kp[d] = r;
    workgroupBarrier();
    if (d < ${HD / 2}u) {
      kc[(p * KVW + (g - ${NH}u) * ${HD}u) / 2u + d] = pack_f16x2(vec2<f32>(kp[2u * d], kp[2u * d + 1u]));
    }` : `
    kc[p * KVW + (g - ${NH}u) * ${HD}u + d] = r;`}
  }
}`;
};

// ---------------------------------------------------------------------------------------------
// Attention for one new token, in three steps (lesson 06):
//   scores  = q · k for every earlier position, divided by sqrt(head size)
//   softmax turns scores into weights that add up to 1
//   values  = weighted sum of the v vectors

export const attnScores = ({ NKV, GROUP, HD, MAXCTX, KV16 = false }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<${kvType(KV16, true)}>;
${kvLoad4("kc", KV16)}
@group(0) @binding(2) var<storage, read> state: State;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;
const GROUP = ${GROUP}u;
const HD = ${HD}u;
var<workgroup> qs: array<vec4<f32>, ${(GROUP * HD) / 4}>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  // Workgroup (j, block): key/value head j, positions block*64 .. block*64+63.
  // Query heads j*GROUP .. j*GROUP+GROUP-1 all use kv head j (grouped-query attention),
  // so each k vector is read once and used for all of them.
  let j = wid.x;
  for (var i = li; i < GROUP * HD / 4u; i += 64u) {
    let o = j * GROUP * HD + 4u * i;
    qs[i] = vec4<f32>(qkv[o], qkv[o + 1u], qkv[o + 2u], qkv[o + 3u]);
  }
  workgroupBarrier();
  let t = wid.y * 64u + li;
  if (t >= state.pos + 1u) { return; }
  var acc: array<f32, ${GROUP}>;
  let kb = (t * ${NKV}u + j) * (HD / 4u);
  for (var d4 = 0u; d4 < HD / 4u; d4++) {
    let k = kc4(kb + d4);
    for (var g = 0u; g < GROUP; g++) { acc[g] += dot(k, qs[g * HD / 4u + d4]); }
  }
  for (var g = 0u; g < GROUP; g++) {
    scores[(j * GROUP + g) * ${MAXCTX}u + t] = acc[g] * ${f32(1 / Math.sqrt(HD))};
  }
}`;

export const softmax = ({ MAXCTX }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> state: State;
@group(0) @binding(1) var<storage, read_write> scores: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let base = wid.x * ${MAXCTX}u;
  let n = state.pos + 1u;
  var m = -3.0e38;
  for (var t = li; t < n; t += 256u) { m = max(m, scores[base + t]); }
  red[li] = m;
  workgroupBarrier();
  ${reduce("red", 256, "max")}
  let mx = red[0];
  workgroupBarrier();
  var s = 0.0;
  for (var t = li; t < n; t += 256u) {
    let e = exp(scores[base + t] - mx);
    scores[base + t] = e;
    s += e;
  }
  red[li] = s;
  workgroupBarrier();
  ${reduce("red", 256)}
  let inv = 1.0 / red[0];
  for (var t = li; t < n; t += 256u) { scores[base + t] = scores[base + t] * inv; }
}`;

export const attnValues = ({ NKV, GROUP, HD, MAXCTX, KV16 = false }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> state: State;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read> vc: array<${kvType(KV16)}>;
${kvLoad1("vc", KV16)}
@group(0) @binding(3) var<storage, read_write> att: array<f32>;
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let h = wid.x;
  let j = h / ${GROUP}u;
  let n = state.pos + 1u;
  let sb = h * ${MAXCTX}u;
  var acc = 0.0;
  for (var t = 0u; t < n; t++) {
    acc += scores[sb + t] * vc1((t * ${NKV}u + j) * ${HD}u + d);
  }
  att[h * ${HD}u + d] = acc;
}`;

// ---------------------------------------------------------------------------------------------
// Small element-wise kernels used when fusion is switched off.

export const add = ({ N }) => /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < ${N}u) { x[g.x] = x[g.x] + y[g.x]; }
}`;

export const siluMul = ({ I }) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= ${I}u) { return; }
  let a = gu[i];
  act[i] = a / (1.0 + exp(-a)) * gu[i + ${I}u];
}`;

export const copy = ({ N }) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < ${N}u) { dst[g.x] = src[g.x]; }
}`;

// ---------------------------------------------------------------------------------------------
// Picking the next token on the GPU, so only 4 bytes ever travel back to the CPU.
// temperature 0: the highest score wins (greedy). temperature > 0: add Gumbel noise to
// score / temperature and take the highest, which samples exactly from softmax(score / temperature).

export const ARGMAX_CHUNK = 1024;

// Picking the next token, in two passes over the scores (each workgroup takes a chunk of 1,024).
//
// Greedy (temperature 0): the highest score wins.
// Sampling: add Gumbel noise to score / temperature and take the highest; that picks each token
// with exactly its softmax probability, without ever computing the softmax. Before that, min-p
// drops every token whose probability is below min_p × the top token's, which in score terms
// means score < top score + temperature · ln(min_p). Small models put a lot of total probability
// on thousands of junk tokens; min-p cuts that tail.
//
// Only ids below VALID are considered: Qwen's score table has 151,936 rows but only 151,669 tokens.

export const chunkMax = ({ VALID }) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> pm: array<f32>;
var<workgroup> bv: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  var m = -3.0e38;
  for (var c = 0u; c < ${ARGMAX_CHUNK / 256}u; c++) {
    let i = wid.x * ${ARGMAX_CHUNK}u + c * 256u + li;
    if (i < ${VALID}u) { m = max(m, logits[i]); }
  }
  bv[li] = m;
  workgroupBarrier();
  ${reduce("bv", 256, "max")}
  if (li == 0u) { pm[wid.x] = bv[0]; }
}`;

export const argmax1 = ({ VALID, NP }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> state: State;
@group(0) @binding(2) var<storage, read_write> pv: array<f32>;
@group(0) @binding(3) var<storage, read_write> pi: array<u32>;
@group(0) @binding(4) var<storage, read> pm: array<f32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn gumbel(i: u32) -> f32 {
  let h = pcg(i ^ pcg(state.seed ^ pcg(state.pos)));
  let u = (f32(h >> 8u) + 0.5) / 16777216.0;
  return -log(-log(u));
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  // The top score overall, from the per-chunk maxima.
  var m = -3.0e38;
  for (var c = li; c < ${NP}u; c += 256u) { m = max(m, pm[c]); }
  bv[li] = m;
  workgroupBarrier();
  ${reduce("bv", 256, "max")}
  let top = bv[0];
  workgroupBarrier();

  let temp = state.temperature;
  let sampling = temp > 0.0;
  let cutoff = select(-3.0e38, top + temp * log(state.min_p), sampling && state.min_p > 0.0);
  var best = -3.0e38;
  var bidx = 0xffffffffu;
  for (var c = 0u; c < ${ARGMAX_CHUNK / 256}u; c++) {
    let i = wid.x * ${ARGMAX_CHUNK}u + c * 256u + li;
    if (i < ${VALID}u) {
      var v = logits[i];
      if (v >= cutoff) {
        if (sampling) { v = v / temp + gumbel(i); }
        if (v > best || (v == best && i < bidx)) { best = v; bidx = i; }
      }
    }
  }
  bv[li] = best;
  bi[li] = bidx;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      let ov = bv[li + k];
      let oi = bi[li + k];
      if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
    }
    workgroupBarrier();
  }
  if (li == 0u) { pv[wid.x] = bv[0]; pi[wid.x] = bi[0]; }
}`;

export const argmax2 = ({ NP }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> pv: array<f32>;
@group(0) @binding(1) var<storage, read> pi: array<u32>;
@group(0) @binding(2) var<storage, read> state: State;
@group(0) @binding(3) var<storage, read_write> tokens: array<u32>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var best = -3.0e38;
  var bidx = 0xffffffffu;
  for (var i = li; i < ${NP}u; i += 256u) {
    let v = pv[i];
    let id = pi[i];
    if (v > best || (v == best && id < bidx)) { best = v; bidx = id; }
  }
  bv[li] = best;
  bi[li] = bidx;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      let ov = bv[li + k];
      let oi = bi[li + k];
      if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
    }
    workgroupBarrier();
  }
  if (li == 0u) { tokens[state.pos + 1u] = bi[0]; }
}`;

// Move to the next position, and size the next token's attention dispatch to the new length.
export const advance = ({ NKV }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read_write> state: State;
@group(0) @binding(1) var<storage, read_write> args: array<u32>;
@compute @workgroup_size(1)
fn main() {
  state.pos = state.pos + 1u;
  let n = state.pos + 1u;
  args[0] = ${NKV}u;
  args[1] = (n + 63u) / 64u;
  args[2] = 1u;
  args[4] = ${NKV}u; // the chunked attention's dispatch size, 16 bytes in
  args[5] = (n + ${ATTN_CHUNK - 1}u) / ${ATTN_CHUNK}u;
  args[6] = 1u;
}`;

// ---------------------------------------------------------------------------------------------
// The same jobs for 8-bit and 4-bit weights (made by tools/export_quant.py).
//
// Each row is cut into groups of 32 weights. A group is stored as 32 small whole numbers (8 or 4
// bits each) plus one float16 scale, and weight = number × scale. Two buffers per matrix:
//   W: the numbers. 8-bit: one byte each. 4-bit: eight per u32, stored as value + 8 (0..15).
//   S: the scales, two float16 per u32.
// Fewer bytes per weight means fewer bytes to stream per token, which is the whole game.

const QUANT = /* wgsl */ `
fn i8x4(u: u32) -> vec4<f32> {
  let v = vec4<i32>(bitcast<i32>(u << 24u), bitcast<i32>(u << 16u), bitcast<i32>(u << 8u), bitcast<i32>(u));
  return vec4<f32>(v >> vec4<u32>(24u));
}
fn i4lo(u: u32) -> vec4<f32> {
  return vec4<f32>(vec4<u32>(u, u >> 4u, u >> 8u, u >> 12u) & vec4<u32>(15u)) - 8.0;
}
fn i4hi(u: u32) -> vec4<f32> {
  return vec4<f32>(vec4<u32>(u >> 16u, u >> 20u, u >> 24u, u >> 28u) & vec4<u32>(15u)) - 8.0;
}
fn scale_at(gi: u32) -> f32 {
  let v = unpack2x16float(S[gi >> 1u]);
  return select(v.x, v.y, (gi & 1u) == 1u);
}`;

// Dot product of one 32-weight group (starting at vec4 index i of W) with 8 vec4s of x starting at xi.
// Written out per bit width so every load is a full 16 bytes.
const groupDot = (BITS, xsName) => BITS === 8
  ? /* wgsl */ `
fn group_dot(i: u32, xi: u32) -> f32 {
  let a = W[i];
  let b = W[i + 1u];
  return dot(i8x4(a.x), ${xsName}[xi]) + dot(i8x4(a.y), ${xsName}[xi + 1u])
       + dot(i8x4(a.z), ${xsName}[xi + 2u]) + dot(i8x4(a.w), ${xsName}[xi + 3u])
       + dot(i8x4(b.x), ${xsName}[xi + 4u]) + dot(i8x4(b.y), ${xsName}[xi + 5u])
       + dot(i8x4(b.z), ${xsName}[xi + 6u]) + dot(i8x4(b.w), ${xsName}[xi + 7u]);
}`
  : /* wgsl */ `
fn group_dot(i: u32, xi: u32) -> f32 {
  let a = W[i];
  return dot(i4lo(a.x), ${xsName}[xi]) + dot(i4hi(a.x), ${xsName}[xi + 1u])
       + dot(i4lo(a.y), ${xsName}[xi + 2u]) + dot(i4hi(a.y), ${xsName}[xi + 3u])
       + dot(i4lo(a.z), ${xsName}[xi + 4u]) + dot(i4hi(a.z), ${xsName}[xi + 5u])
       + dot(i4lo(a.w), ${xsName}[xi + 6u]) + dot(i4hi(a.w), ${xsName}[xi + 7u]);
}`;

export const Q_ROWS_PER_WG = 8; // 32 threads per row, one 32-weight group per thread per step

export const matvecQ = ({ N, K, BITS, norm = false, add = false, eps = 1e-6 }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
${norm ? "@group(0) @binding(4) var<storage, read> nw: array<u32>;" : ""}
${QUANT}
var<workgroup> xs: array<vec4<f32>, ${K / 4}>;
var<workgroup> red: array<f32, 256>;
${groupDot(BITS, "xs")}
const N = ${N}u;
const GPR = ${K / 32}u;          // groups per row
const VPG = ${BITS / 4}u;        // vec4<u32> per group
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  ${stageInput({ K, norm, eps })}
  let lane = li % 32u;
  let n = wid.x * ${Q_ROWS_PER_WG}u + li / 32u;
  var acc = 0.0;
  if (n < N) {
    for (var j = lane; j < GPR; j += 32u) {
      let gi = n * GPR + j;
      acc += group_dot(gi * VPG, j * 8u) * scale_at(gi);
    }
  }
  red[li] = acc;
  workgroupBarrier();
  for (var k = 16u; k > 0u; k >>= 1u) {
    if (lane < k) { red[li] += red[li + k]; }
    workgroupBarrier();
  }
  if (lane == 0u && n < N) {
    let v = red[li] * inv;
    ${add ? "y[n] = y[n] + v;" : "y[n] = v;"}
  }
}`;

export const gateUpQ = ({ I, K, BITS, eps }) => /* wgsl */ `
${BF16}
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<f32>;
@group(0) @binding(3) var<storage, read_write> act: array<f32>;
@group(0) @binding(4) var<storage, read> nw: array<u32>;
${QUANT}
var<workgroup> xs: array<vec4<f32>, ${K / 4}>;
var<workgroup> red: array<f32, 256>;
var<workgroup> red2: array<f32, 256>;
${groupDot(BITS, "xs")}
const I = ${I}u;
const GPR = ${K / 32}u;
const VPG = ${BITS / 4}u;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  ${stageInput({ K, norm: true, eps })}
  let lane = li % 32u;
  let n = wid.x * ${Q_ROWS_PER_WG}u + li / 32u;
  var ag = 0.0;
  var au = 0.0;
  for (var j = lane; j < GPR; j += 32u) {
    let gg = n * GPR + j;
    let gu = (n + I) * GPR + j;
    ag += group_dot(gg * VPG, j * 8u) * scale_at(gg);
    au += group_dot(gu * VPG, j * 8u) * scale_at(gu);
  }
  red[li] = ag;
  red2[li] = au;
  workgroupBarrier();
  for (var k = 16u; k > 0u; k >>= 1u) {
    if (lane < k) { red[li] += red[li + k]; red2[li] += red2[li + k]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let g = red[li] * inv;
    let u = red2[li] * inv;
    act[n] = g / (1.0 + exp(-g)) * u;
  }
}`;

// One thread per row, reading x straight from memory: the quantized counterpart of matvecNaive.
export const matvecNaiveQ = ({ N, K, BITS }) => /* wgsl */ `
@group(0) @binding(0) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
${QUANT}
${groupDot(BITS, "xin")}
const N = ${N}u;
const GPR = ${K / 32}u;
const VPG = ${BITS / 4}u;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = g.x;
  if (n >= N) { return; }
  var acc = 0.0;
  for (var j = 0u; j < GPR; j++) {
    let gi = n * GPR + j;
    acc += group_dot(gi * VPG, j * 8u) * scale_at(gi);
  }
  y[n] = acc;
}`;

export const embedQ = ({ H, BITS }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<u32>;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read> state: State;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
${QUANT}
const PER = ${32 / BITS}u;       // weights per u32
const WPR = ${(H * BITS) / 32}u; // u32 words per row
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= WPR) { return; }
  let row = tokens[state.pos];
  let u = W[row * WPR + i];
  let k0 = i * PER;
  let s = scale_at((row * ${H}u + k0) / 32u);
  ${BITS === 8
    ? "let v = i8x4(u) * s; x[k0] = v.x; x[k0 + 1u] = v.y; x[k0 + 2u] = v.z; x[k0 + 3u] = v.w;"
    : `let a = i4lo(u) * s; let b = i4hi(u) * s;
  x[k0] = a.x; x[k0 + 1u] = a.y; x[k0 + 2u] = a.z; x[k0 + 3u] = a.w;
  x[k0 + 4u] = b.x; x[k0 + 5u] = b.y; x[k0 + 6u] = b.z; x[k0 + 7u] = b.w;`}
}`;

// ---------------------------------------------------------------------------------------------
// Matrix × vector with subgroups: the fastest version.
//
// A subgroup is a fixed bundle of 32 threads that run in lockstep and can add up a value across
// all 32 of them in one instruction (subgroupAdd), with no shared memory and no barriers. Here
// one subgroup owns RPS whole rows: lane i takes 32-weight chunks i, i+32, i+64, ... of every one
// of its rows, so x is read straight from memory into registers, each thread has RPS loads in
// flight at once, and nothing ever waits on a barrier.
//
// The RMSNorm in front of a matrix also comes almost for free: the 32 lanes between them see all
// of x, so the sum of squares is one more subgroupAdd.
//
// fmt: "bf16" (16-bit weights, no scales) or 8 / 4 (quantized: weights W plus scales S).
// gateUp: W holds gate rows then up rows; the output is SiLU(gate) · up.

// How many rows each subgroup takes (RPS), threads per workgroup, and how many subgroups share
// each row (KS, below). Tuned with web/tune.html.
//
// M4 Pro: the sweet spot is each lane loading about 64 bytes of weights per step (128 for the
// huge output-scores matrix), whatever the format. Fewer and the loads can't cover the memory
// latency; more and the registers run out.
//
// NVIDIA (an RTX 3070 Ti Laptop GPU; see results/nvidia-rtx-3070-ti.md): its memory takes longer
// to answer, so it wants far more loads in flight: 8 rows per subgroup, 16 for the output scores
// and for 4- and 16-bit matrices that aren't gate+up, one subgroup per workgroup. The matrices with
// only 1,024 rows would then leave the GPU half idle, so they take 4 rows each, or, when K is a
// multiple of 3,072, 8 rows with each row's chunks split between 3 subgroups (KS).
const CHUNK_BYTES = { bf16: 64, 8: 32, 4: 16 }; // bytes per 32-weight chunk
export const sgKind = (info) => (info?.vendor === "nvidia" ? "nvidia" : "");
export function sgConfig(N, fmt, gateUp = false, gpu = "", K = 1024) {
  if (gpu === "nvidia") {
    if (N <= 1024) return (K / 1024) % 3 === 0 ? { RPS: 8, THREADS: 96, KS: 3 } : { RPS: 4, THREADS: 32, KS: 1 };
    return { RPS: N > 65536 || (!gateUp && fmt !== 8) ? 16 : 8, THREADS: 32, KS: 1 };
  }
  const big = N > 65536;
  const target = big ? 128 : 64;
  const RPS = Math.max(1, target / (CHUNK_BYTES[fmt] * (gateUp ? 2 : 1)));
  return { RPS, THREADS: big ? 128 : 64, KS: 1 };
}
export const sgRowsPerWorkgroup = (N, fmt, gateUp = false, gpu = "", K = 1024) => {
  const { RPS, THREADS, KS } = sgConfig(N, fmt, gateUp, gpu, K);
  return (THREADS / 32 / KS) * RPS;
};

// Code for the dot product of one 32-weight chunk (starting at vec4 index `b` of W) with x0..x7.
const chunkDot = (fmt, b) => {
  const x = (i) => `x${i}`;
  if (fmt === "bf16") {
    const lines = [0, 1, 2, 3].map((i) => `let w${i} = W[${b} + ${i}u];`).join(" ");
    const terms = [0, 1, 2, 3].flatMap((i) => [`dot(unpack8(w${i}, 0u), ${x(2 * i)})`, `dot(unpack8(w${i}, 1u), ${x(2 * i + 1)})`]);
    return { lines, expr: terms.join(" + ") };
  }
  if (fmt === 8) {
    const lines = `let w0 = W[${b}]; let w1 = W[${b} + 1u];`;
    const terms = ["w0.x", "w0.y", "w0.z", "w0.w", "w1.x", "w1.y", "w1.z", "w1.w"].map((u, i) => `dot(i8x4(${u}), ${x(i)})`);
    return { lines, expr: terms.join(" + ") };
  }
  const lines = `let w0 = W[${b}];`;
  const terms = ["x", "y", "z", "w"].flatMap((c, i) => [`dot(i4lo(w0.${c}), ${x(2 * i)})`, `dot(i4hi(w0.${c}), ${x(2 * i + 1)})`]);
  return { lines, expr: terms.join(" + ") };
};

// KS > 1 splits each row's chunks between KS subgroups of the workgroup, for matrices with too few
// rows to keep a big GPU busy otherwise. Each subgroup sums its share, the shares meet in
// workgroup memory, and the first subgroup of the KS finishes the rows.
export const matvecSG = ({ N, K, fmt, norm = false, add = false, gateUp = false, eps = 1e-6, gpu = "",
                          RPS, THREADS, KS }) => {
  const c = sgConfig(N, fmt, gateUp, gpu, K);
  RPS ??= c.RPS; THREADS ??= c.THREADS; KS ??= c.KS;
  const quant = fmt !== "bf16";
  const VPC = fmt === "bf16" ? 4 : fmt / 4; // vec4<u32> per 32-weight chunk
  const GPR = K / 32;                        // chunks per row
  if (GPR % 32) throw new Error(`matvecSG needs K to be a multiple of 1024, got ${K}`);
  const ITER = GPR / 32;                     // chunks per lane per row
  const SGS = THREADS / 32;                  // subgroups per workgroup
  if (SGS % KS || ITER % KS) throw new Error(`matvecSG: ${KS} subgroups per row doesn't divide ${SGS} subgroups or ${ITER} steps`);
  const RG = SGS / KS;                       // groups of rows per workgroup
  const NV = gateUp ? 2 * RPS : RPS;         // sums per subgroup
  // Output rows handled by this subgroup, and the weight rows each one reads.
  const outs = Array.from({ length: RPS }, (_, r) => r);
  const dots = gateUp
    ? outs.flatMap((r) => [{ name: `g${r}`, row: `n0 + ${r}u` }, { name: `u${r}`, row: `n0 + ${r}u + ${N}u` }])
    : outs.map((r) => ({ name: `a${r}`, row: `n0 + ${r}u` }));
  let bind = 0;
  const B = (decl) => `@group(0) @binding(${bind++}) ${decl};`;
  const body = dots.map(({ name, row }) => {
    const gi = `${name}_gi`;
    const { lines, expr } = chunkDot(fmt, `${gi} * ${VPC}u`);
    return `{ let ${gi} = (${row}) * ${GPR}u + j; ${lines} ${name} += (${expr})${quant ? ` * scale_at(${gi})` : ""}; }`;
  }).join("\n      ");
  // Every subgroupAdd comes before the first store. Each store is behind `if (lane == r)`, and on
  // NVIDIA under Direct3D 12 the lanes didn't always come back together after that if: a
  // subgroupAdd placed after it summed only some of the lanes, so every row but the first came out
  // wrong (found with web/sgcheck.html on an RTX 3070 Ti).
  const sums = outs.map((r) => gateUp
    ? `let g${r}s = subgroupAdd(g${r}) * inv; let u${r}s = subgroupAdd(u${r}) * inv; let v${r} = g${r}s / (1.0 + exp(-g${r}s)) * u${r}s;`
    : `let v${r} = subgroupAdd(a${r}) * inv;`).join("\n  ");
  const finish = sums + "\n  " + outs.map((r) => {
    const store = add ? `y[n0 + ${r}u] = y[n0 + ${r}u] + v${r};` : `y[n0 + ${r}u] = v${r};`;
    return `if (lane == ${r}u) { ${store} }`;
  }).join("\n  ");
  // With KS > 1: every subgroupAdd first (as above), then lane 0 posts the subgroup's sums (row r's
  // at r, and its up row's at RPS + r), and after the barrier lane r of the first subgroup adds up
  // row r's KS shares and stores it.
  const slot = `(rg * ${KS}u + kp) * ${NV}u`;
  const finishSplit = `${dots.map(({ name }) => `let ${name}s = subgroupAdd(${name});`).join(" ")}
  ${norm ? "let sss = subgroupAdd(ss);" : ""}
  if (lane == 0u) {
    ${outs.flatMap((r) => (gateUp ? [[`g${r}`, r], [`u${r}`, RPS + r]] : [[`a${r}`, r]])).map(([name, i]) => `part[${slot} + ${i}u] = ${name}s;`).join(" ")}
    ${norm ? `ssp[rg * ${KS}u + kp] = sss;` : ""}
  }
  workgroupBarrier();
  if (kp == 0u && lane < ${RPS}u) {
    let n = n0 + lane;
    var t = 0.0;${gateUp ? " var tu = 0.0;" : ""}${norm ? " var tss = 0.0;" : ""}
    for (var k = 0u; k < ${KS}u; k++) {
      let at = (rg * ${KS}u + k) * ${NV}u + lane;
      t += part[at];${gateUp ? ` tu += part[at + ${RPS}u];` : ""}${norm ? ` tss += ssp[rg * ${KS}u + k];` : ""}
    }
    let inv = ${norm ? `1.0 / sqrt(tss / f32(${K}u) + ${f32(eps)})` : "1.0"};
    ${gateUp ? "let g = t * inv; let v = g / (1.0 + exp(-g)) * (tu * inv);" : "let v = t * inv;"}
    ${add ? "y[n] = y[n] + v;" : "y[n] = v;"}
  }`;
  return /* wgsl */ `
enable subgroups;
${BF16}
${B("var<storage, read> W: array<vec4<u32>>")}
${quant ? B("var<storage, read> S: array<u32>") : ""}
${B("var<storage, read> xin: array<vec4<f32>>")}
${B("var<storage, read_write> y: array<f32>")}
${norm ? B("var<storage, read> nw: array<vec4<u32>>") : ""}
${quant ? QUANT : ""}
${KS > 1 ? `var<workgroup> part: array<f32, ${SGS * NV}>;${norm ? `\nvar<workgroup> ssp: array<f32, ${SGS}>;` : ""}` : ""}
@compute @workgroup_size(${THREADS})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
  ${KS > 1
    ? `let rg = (li / 32u) / ${KS}u; let kp = (li / 32u) % ${KS}u; // row group, and which share of the chunks
  let n0 = (wid.x * ${RG}u + rg) * ${RPS}u;`
    : `let n0 = (wid.x * ${THREADS / 32}u + li / 32u) * ${RPS}u;`}
  ${dots.map(({ name }) => `var ${name} = 0.0;`).join(" ")}
  var ss = 0.0;
  for (var it = ${KS > 1 ? `kp * ${ITER / KS}u` : "0u"}; it < ${KS > 1 ? `kp * ${ITER / KS}u + ${ITER / KS}u` : `${ITER}u`}; it++) {
    let j = it * 32u + lane; // this lane's chunk of every row
    ${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => `var x${i} = xin[j * 8u + ${i}u];`).join(" ")}
    ${norm
      ? `ss += ${[0, 1, 2, 3, 4, 5, 6, 7].map((i) => `dot(x${i}, x${i})`).join(" + ")};
    ${[0, 1, 2, 3].map((m) => `let nw${m} = nw[j * 4u + ${m}u]; x${2 * m} *= unpack8(nw${m}, 0u); x${2 * m + 1} *= unpack8(nw${m}, 1u);`).join("\n    ")}`
      : ""}
    ${body}
  }
  ${KS > 1 ? finishSplit : `${norm ? `let inv = 1.0 / sqrt(subgroupAdd(ss) / f32(${K}u) + ${f32(eps)});` : "let inv = 1.0;"}
  ${finish}`}
}`;
};

// ---------------------------------------------------------------------------------------------
// Attention in two passes, split along the context ("flash-decoding").
//
// The three-kernel version above has one workgroup per head walk every position, which leaves
// most of the GPU idle. Here the positions are cut into chunks of ATTN_CHUNK and every
// (kv head, chunk) pair gets its own workgroup. Each one computes its chunk's scores, their
// softmax *within the chunk* (remembering the chunk's max m and sum l), and the chunk's weighted
// sum of v. A second small kernel merges the chunks: rescale each by exp(m_c - M), where M is the
// overall max, and divide by the rescaled total of the l's. Same answer as one big softmax.

export const ATTN_CHUNK = 32;

export const attnPartial = ({ NKV, GROUP, HD, MAXCTX, KV16 = false }) => {
  const CH = ATTN_CHUNK;
  if (HD !== 4 * CH) throw new Error("attnPartial assumes head size = 4 × chunk size");
  const tree = (op) => `
  for (var k = ${CH / 2}u; k > 0u; k >>= 1u) {
    if (li < GROUP * CH && li % CH < k) { red[li] = ${op}(red[li], red[li + k]); }
    workgroupBarrier();
  }`;
  return /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<${kvType(KV16, true)}>;
@group(0) @binding(2) var<storage, read> vc: array<${kvType(KV16, true)}>;
@group(0) @binding(3) var<storage, read> state: State;
@group(0) @binding(4) var<storage, read_write> part: array<vec4<f32>>;
${kvLoad4("kc", KV16)}
${kvLoad4("vc", KV16)}
@group(0) @binding(5) var<storage, read_write> ml: array<vec2<f32>>;
const CH = ${CH}u;
const GROUP = ${GROUP}u;
const HD = ${HD}u;
const HD4 = ${HD / 4}u;
const MAXCH = ${MAXCTX / CH}u;
var<workgroup> qs: array<vec4<f32>, ${(GROUP * HD) / 4}>;
var<workgroup> part4: array<f32, ${GROUP * CH * 4}>;
var<workgroup> p: array<f32, ${GROUP * CH}>;
var<workgroup> red: array<f32, ${GROUP * CH}>;
var<workgroup> mx: array<f32, ${GROUP}>;
var<workgroup> osum: array<vec4<f32>, ${GROUP * 4 * (HD / 4)}>;
fn sum(a: f32, b: f32) -> f32 { return a + b; }
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let j = wid.x;               // kv head; query heads j*GROUP .. j*GROUP+GROUP-1 share it
  let c = wid.y;               // chunk
  let t0 = c * CH;             // its first position
  let n = state.pos + 1u;
  for (var i = li; i < GROUP * HD4; i += HD) {
    let o = j * GROUP * HD + 4u * i;
    qs[i] = vec4<f32>(qkv[o], qkv[o + 1u], qkv[o + 2u], qkv[o + 3u]);
  }
  workgroupBarrier();

  // 1. Scores. 4 threads per position, each doing a quarter of the dot product with q.
  {
    let tl = li / 4u;
    let qd = li % 4u;
    var a: array<f32, ${GROUP}>;
    let kb = ((t0 + tl) * ${NKV}u + j) * HD4 + qd * (HD4 / 4u);
    for (var d = 0u; d < HD4 / 4u; d++) {
      let k = kc4(kb + d);
      for (var g = 0u; g < GROUP; g++) { a[g] += dot(k, qs[g * HD4 + qd * (HD4 / 4u) + d]); }
    }
    for (var g = 0u; g < GROUP; g++) { part4[(g * CH + tl) * 4u + qd] = a[g]; }
  }
  workgroupBarrier();
  // Thread g*CH + t now owns score (query head g, position t); positions past the end get -∞.
  if (li < GROUP * CH) {
    let s = (part4[li * 4u] + part4[li * 4u + 1u] + part4[li * 4u + 2u] + part4[li * 4u + 3u]) * ${f32(1 / Math.sqrt(HD))};
    p[li] = select(-3.0e38, s, t0 + li % CH < n);
    red[li] = p[li];
  }
  workgroupBarrier();

  // 2. Softmax inside the chunk: max, exp, sum (each a 5-step tree over the chunk's 32 scores).
  ${tree("max")}
  if (li < GROUP) { mx[li] = red[li * CH]; }
  workgroupBarrier();
  if (li < GROUP * CH) {
    let e = exp(p[li] - mx[li / CH]);
    p[li] = e;
    red[li] = e;
  }
  workgroupBarrier();
  ${tree("sum")}
  if (li < GROUP) { ml[(j * GROUP + li) * MAXCH + c] = vec2<f32>(mx[li], red[li * CH]); }

  // 3. Weighted sum of v. Thread (tq, d4) takes dims 4·d4..4·d4+3 of positions tq, tq+4, ...;
  //    the loop has a fixed length so all 8 loads can be in flight at once.
  let d4 = li % HD4;
  let tq = li / HD4;
  var o: array<vec4<f32>, ${GROUP}>;
  for (var i = 0u; i < CH / 4u; i++) {
    let t = tq + 4u * i;
    let v = select(vec4<f32>(0.0), vc4(((t0 + t) * ${NKV}u + j) * HD4 + d4), t0 + t < n);
    for (var g = 0u; g < GROUP; g++) { o[g] += p[g * CH + t] * v; }
  }
  for (var g = 0u; g < GROUP; g++) { osum[(g * 4u + tq) * HD4 + d4] = o[g]; }
  workgroupBarrier();
  if (li < GROUP * HD4) {
    let g = li / HD4;
    let b = g * 4u * HD4 + d4;
    let h = j * GROUP + g;
    part[(h * MAXCH + c) * HD4 + li % HD4] = osum[b] + osum[b + HD4] + osum[b + 2u * HD4] + osum[b + 3u * HD4];
  }
}`;
};

export const attnCombine = ({ HD, MAXCTX }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read> ml: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> state: State;
@group(0) @binding(3) var<storage, read_write> att: array<f32>;
const CH = ${ATTN_CHUNK}u;
const HD = ${HD}u;
const MAXCH = ${MAXCTX / ATTN_CHUNK}u;
var<workgroup> wts: array<f32, MAXCH>;
var<workgroup> red: array<f32, ${HD}>;
@compute @workgroup_size(${HD})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let h = wid.x;
  let nc = (state.pos + CH) / CH; // chunks in use: ceil((pos + 1) / CH)
  // Overall max M, one chunk per thread.
  var M = -3.0e38;
  for (var c = li; c < nc; c += HD) { M = max(M, ml[h * MAXCH + c].x); }
  red[li] = M;
  workgroupBarrier();
  ${reduce("red", 128, "max")}
  M = red[0];
  workgroupBarrier();
  // Each chunk's weight exp(m_c - M), and the total of the rescaled sums.
  var l = 0.0;
  for (var c = li; c < nc; c += HD) {
    let st = ml[h * MAXCH + c];
    let w = exp(st.x - M);
    wts[c] = w;
    l += st.y * w;
  }
  red[li] = l;
  workgroupBarrier();
  ${reduce("red", 128)}
  let inv = 1.0 / red[0];
  var o = 0.0;
  for (var c = 0u; c < nc; c++) { o += part[(h * MAXCH + c) * HD + li] * wts[c]; }
  att[h * HD + li] = o * inv;
}`;

// ---------------------------------------------------------------------------------------------
// Recording attention for the page's attention view. After a layer's softmax, `scores` holds,
// for every query head, how much the current position attends to each earlier position. This
// averages the heads and stores the row at a triangular offset: row p (p + 1 numbers) starts at
// p(p + 1)/2. One recorder buffer per layer, bound as a sub-range.

export const LENS_MAX = 512;
export const lensSize = (n) => (n * (n + 1)) / 2;

export const lensCapture = ({ NH, MAXCTX }) => /* wgsl */ `
${STATE}
@group(0) @binding(0) var<storage, read> state: State;
@group(0) @binding(1) var<storage, read> scores: array<f32>;
@group(0) @binding(2) var<storage, read_write> lens: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let p = state.pos;
  if (p >= ${LENS_MAX}u) { return; }
  let base = p * (p + 1u) / 2u;
  for (var t = li; t <= p; t += 256u) {
    var s = 0.0;
    for (var h = 0u; h < ${NH}u; h++) { s += scores[h * ${MAXCTX}u + t]; }
    lens[base + t] = s / ${NH}.0;
  }
}`;

// ---------------------------------------------------------------------------------------------
// Prefill: the prompt in batches of up to PREFILL_BATCH positions at once.
//
// One position at a time, every weight is read from memory once per prompt token and the GPU's
// arithmetic units mostly wait for it. With T positions at once, each weight is read once per
// batch and used T times: matrix × vector becomes matrix × matrix, and the limit becomes
// arithmetic, not memory. Activations become [T, width] arrays, one row per position. The batch's
// first position and size live in a small `batch` buffer, written before each batch is queued.

export const PREFILL_BATCH = 256;

// Embedding rows for positions p0 .. p0+T-1. fmt: "bf16", 8 or 4 (the embedding table's format).
export const embedRows = ({ H, fmt }) => {
  const q = fmt !== "bf16";
  const PER = q ? 32 / fmt : 2; // weights per u32
  return /* wgsl */ `
${BATCH}
${BF16}
${q ? QUANT : ""}
@group(0) @binding(0) var<storage, read> W: array<u32>;
${q ? "@group(0) @binding(1) var<storage, read> S: array<u32>;" : ""}
@group(0) @binding(${q ? 2 : 1}) var<storage, read> tokens: array<u32>;
@group(0) @binding(${q ? 3 : 2}) var<storage, read> batch: Batch;
@group(0) @binding(${q ? 4 : 3}) var<storage, read_write> x: array<f32>;
const WPR = ${H / PER}u; // u32 words per row
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  let t = g.y;
  if (i >= WPR || t >= batch.T) { return; }
  let row = tokens[batch.p0 + t];
  let u = W[row * WPR + i];
  let k0 = i * ${PER}u;
  let o = t * ${H}u + k0;
  ${!q ? "x[o] = bf16lo(u); x[o + 1u] = bf16hi(u);"
    : fmt === 8 ? `let v = i8x4(u) * scale_at((row * ${H}u + k0) / 32u);
  x[o] = v.x; x[o + 1u] = v.y; x[o + 2u] = v.z; x[o + 3u] = v.w;`
    : `let s = scale_at((row * ${H}u + k0) / 32u);
  let a = i4lo(u) * s;
  let b = i4hi(u) * s;
  x[o] = a.x; x[o + 1u] = a.y; x[o + 2u] = a.z; x[o + 3u] = a.w;
  x[o + 4u] = b.x; x[o + 5u] = b.y; x[o + 6u] = b.z; x[o + 7u] = b.w;`}
}`;
};

// RMSNorm of each row: one workgroup per position.
export const rmsnormRows = ({ N, eps }) => /* wgsl */ `
${BATCH}
${BF16}
@group(0) @binding(0) var<storage, read> xin: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> batch: Batch;
${BF16_AT("w")}
const N = ${N}u;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let t = wid.x;
  if (t >= batch.T) { return; }
  let o = t * N;
  var s = 0.0;
  for (var i = li; i < N; i += 256u) { let v = xin[o + i]; s += v * v; }
  red[li] = s;
  workgroupBarrier();
  ${reduce("red", 256)}
  let inv = 1.0 / sqrt(red[0] / f32(N) + ${f32(eps)});
  for (var i = li; i < N; i += 256u) { out[o + i] = xin[o + i] * inv * w_at(i); }
}`;

// Matrix × matrix: Y[t, n] = Σ_k X[t, k] · W[n, k] for every position t of the batch.
//
// Each workgroup makes a 64 × 64 tile of Y (64 positions × 64 outputs). It walks along k in steps
// of 32 (one quantization group): 256 threads copy a 64 × 32 slice of X and of W (decoded to
// float32) into workgroup memory, then each thread multiplies out a 4 × 4 block of the tile from
// there. Every weight loaded is used for 64 positions, and every x for 64 outputs.
// add: Y += instead of Y = (the residual adds after the output and down projections).
export const MM_TILE = 64;
export const matmul = ({ N, K, fmt, add = false }) => {
  if (N % 64 || K % 32) throw new Error("matmul needs N % 64 == 0 and K % 32 == 0");
  const q = fmt !== "bf16";
  // Eight consecutive weights of row n from column kk (a multiple of 8), as two vec4s.
  // All three formats hold eight weights in one load: 16 bytes (bf16), 8 bytes (8-bit), 4 bytes (4-bit).
  const wType = fmt === "bf16" ? "vec4<u32>" : fmt === 8 ? "vec2<u32>" : "u32";
  const w8 = fmt === "bf16" ? `
  let u = W[(n * K + kk) / 8u];
  return array<vec4<f32>, 2>(vec4<f32>(bf16lo(u.x), bf16hi(u.x), bf16lo(u.y), bf16hi(u.y)),
                             vec4<f32>(bf16lo(u.z), bf16hi(u.z), bf16lo(u.w), bf16hi(u.w)));`
    : fmt === 8 ? `
  let u = W[(n * K + kk) / 8u];
  let s = scale_at((n * K + kk) / 32u);
  return array<vec4<f32>, 2>(i8x4(u.x) * s, i8x4(u.y) * s);`
    : `
  let u = W[(n * K + kk) / 8u];
  let s = scale_at((n * K + kk) / 32u);
  return array<vec4<f32>, 2>(i4lo(u) * s, i4hi(u) * s);`;
  const nb = q ? 2 : 1;
  return /* wgsl */ `
${BATCH}
${BF16}
${q ? QUANT : ""}
@group(0) @binding(0) var<storage, read> W: array<${wType}>;
${q ? "@group(0) @binding(1) var<storage, read> S: array<u32>;" : ""}
@group(0) @binding(${nb}) var<storage, read> xin: array<vec4<f32>>;
@group(0) @binding(${nb + 1}) var<storage, read_write> y: array<f32>;
@group(0) @binding(${nb + 2}) var<storage, read> batch: Batch;
const N = ${N}u;
const K = ${K}u;
var<workgroup> xs: array<f32, 2048>; // [32 k][64 positions]
var<workgroup> ws: array<f32, 2048>; // [32 k][64 outputs]
fn w8(n: u32, kk: u32) -> array<vec4<f32>, 2> {${w8}
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let n0 = wid.x * 64u;
  let m0 = wid.y * 64u;
  let T = batch.T;
  // Multiplying: thread (tx, ty) owns positions ty + 16i and outputs tx + 16j, i, j = 0..3, so
  // neighbouring threads read neighbouring workgroup memory.
  let tx = li % 16u;
  let ty = li / 16u;
  // Loading: thread li copies 8 consecutive k's (from kb) of row r of both slices.
  let r = li / 4u;
  let kb = (li % 4u) * 8u;
  var acc: array<vec4<f32>, 4>;
  for (var k0 = 0u; k0 < K; k0 += 32u) {
    var xa = vec4<f32>(0.0);
    var xb = vec4<f32>(0.0);
    if (m0 + r < T) {
      let xi = ((m0 + r) * K + k0 + kb) / 4u;
      xa = xin[xi];
      xb = xin[xi + 1u];
    }
    var wv = w8(n0 + r, k0 + kb);
    for (var e = 0u; e < 4u; e++) {
      xs[(kb + e) * 64u + r] = xa[e];
      xs[(kb + 4u + e) * 64u + r] = xb[e];
      ws[(kb + e) * 64u + r] = wv[0][e];
      ws[(kb + 4u + e) * 64u + r] = wv[1][e];
    }
    workgroupBarrier();
    for (var k = 0u; k < 32u; k++) {
      let a = vec4<f32>(xs[k * 64u + ty], xs[k * 64u + ty + 16u], xs[k * 64u + ty + 32u], xs[k * 64u + ty + 48u]);
      let b = vec4<f32>(ws[k * 64u + tx], ws[k * 64u + tx + 16u], ws[k * 64u + tx + 32u], ws[k * 64u + tx + 48u]);
      acc[0] += a.x * b;
      acc[1] += a.y * b;
      acc[2] += a.z * b;
      acc[3] += a.w * b;
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = m0 + ty + 16u * i;
    if (m < T) {
      for (var j = 0u; j < 4u; j++) {
        let o = m * N + n0 + tx + 16u * j;
        y[o] = ${add ? "y[o] + " : ""}acc[i][j];
      }
    }
  }
}`;
};

// Causal attention for every position of a batch: position p attends to keys 0..p, which are all
// in the cache by now (earlier batches, plus this batch's, written by qkNormRopeStore ROWS).
// One 32-lane subgroup per (position, kv head): each lane holds 4 of the 128 dimensions of the
// group's query heads, and one subgroupAdd per key finishes each dot product. Softmax is computed
// on the fly ("online"): a running max m, running sum l and running output o, rescaled whenever
// the max grows, so the scores never need to be stored.
export const attnPrefill = ({ NH, NKV, GROUP, HD, KV16 = false }) => {
  if (HD !== 128) throw new Error("attnPrefill assumes head size 128 (32 lanes × 4)");
  const HD4 = HD / 4, NQ4 = (NH * HD) / 4, QKVW4 = ((NH + 2 * NKV) * HD) / 4;
  return /* wgsl */ `
enable subgroups;
${BATCH}
@group(0) @binding(0) var<storage, read> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${kvType(KV16, true)}>;
@group(0) @binding(2) var<storage, read> vc: array<${kvType(KV16, true)}>;
@group(0) @binding(3) var<storage, read> batch: Batch;
@group(0) @binding(4) var<storage, read_write> att: array<vec4<f32>>;
${kvLoad4("kc", KV16)}
${kvLoad4("vc", KV16)}
const GROUP = ${GROUP}u;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let t = wid.x;               // row of the batch
  let j = wid.y;               // kv head; query heads j*GROUP .. j*GROUP+GROUP-1 share it
  if (t >= batch.T) { return; }
  let p = batch.p0 + t;
  var q: array<vec4<f32>, ${GROUP}>;
  var o: array<vec4<f32>, ${GROUP}>;
  var m: array<f32, ${GROUP}>;
  var l: array<f32, ${GROUP}>;
  for (var g = 0u; g < GROUP; g++) {
    q[g] = qkv[t * ${QKVW4}u + (j * GROUP + g) * ${HD4}u + lane];
    m[g] = -3.0e38;
  }
  for (var s = 0u; s <= p; s++) {
    let i = (s * ${NKV}u + j) * ${HD4}u + lane;
    let k = kc4(i);
    let v = vc4(i);
    for (var g = 0u; g < GROUP; g++) {
      let sc = subgroupAdd(dot(q[g], k)) * ${f32(1 / Math.sqrt(HD))};
      let mn = max(m[g], sc);
      let c = exp(m[g] - mn);
      let e = exp(sc - mn);
      l[g] = l[g] * c + e;
      o[g] = o[g] * c + e * v;
      m[g] = mn;
    }
  }
  for (var g = 0u; g < GROUP; g++) {
    att[t * ${NQ4}u + (j * GROUP + g) * ${HD4}u + lane] = o[g] / l[g];
  }
}`;
};

// SiLU(gate) × up for every row: gu is [T, 2I] (gate then up), act is [T, I].
export const siluMulRows = ({ I }) => /* wgsl */ `
${BATCH}
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> act: array<f32>;
@group(0) @binding(2) var<storage, read> batch: Batch;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  let t = g.y;
  if (i >= ${I}u || t >= batch.T) { return; }
  let a = gu[t * ${2 * I}u + i];
  act[t * ${I}u + i] = a / (1.0 + exp(-a)) * gu[t * ${2 * I}u + ${I}u + i];
}`;

// Copy the batch's last row into a single vector (the hidden state the next token is picked from).
export const copyLastRow = ({ N }) => /* wgsl */ `
${BATCH}
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> batch: Batch;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < ${N}u) { dst[g.x] = src[(batch.T - 1u) * ${N}u + g.x]; }
}`;

// ---------------------------------------------------------------------------------------------
// Attention in one job, for short conversations. The fused path above takes three dispatches per
// layer: q/k norm + RoPE + cache write, then the chunks, then the merge. While the conversation is
// short each of those is mostly fixed start-up cost, so this kernel does all three in one: one
// workgroup per query head normalizes and rotates its q, works out its KV head's new k and v
// itself (the cache write is left to the first head of each group, so nothing waits on another
// workgroup), then runs one ordinary softmax over every position. The result goes back over q in
// place, which is where the output projection reads it from on this path.
//
// Most of its time is fixed cost, not reading the cache, so it leans on subgroups to keep the
// workgroup-wide barriers down to four: one 32-lane subgroup holds a whole 128-number head (4 per
// lane), so a head's norm is one subgroupAdd and RoPE's partner half is one subgroupShuffleXor.
// The CPU picks this kernel or the chunked one per step, from the position it knows that step has.
//
// No lane skips a step on its own before a subgroup operation: every lane runs the same loops, and
// `select` picks the values that count. The subgroup matrix kernel (matvecSG) showed why: on an
// RTX 3070 Ti under Direct3D 12, lanes that took different sides of an `if` didn't always come
// back together, and the next subgroup operation saw only some of them. When a model loads it
// checks this kernel against the CPU too (selftest.js), and uses the chunked one if it's wrong.

export const SHORT_MAX = 1024; // most positions this kernel is used for (it sizes its on-chip arrays)

export const attnShort = ({ NH, NKV, GROUP, HD, eps, KV16 = false, TH = 512 }) => {
  if (HD !== 128) throw new Error("attnShort assumes a head of 128 numbers: 4 per lane of a 32-lane subgroup");
  const HD4 = HD / 4, TL = TH / 4, NSG = TH / 32;
  // With a 16-bit cache, this position's own k and v are rounded the way the cache stores them,
  // so the newest position is scored with the same numbers every later token will read back.
  // (Rounded with the kernels' own f16_bits, nearest and ties to even, like the other cache writes.)
  const round = KV16
    ? (v) => `vec4<f32>(unpack2x16float(pack_f16x2(${v}.xy)), unpack2x16float(pack_f16x2(${v}.zw)))`
    : (v) => v;
  const packed = KV16 ? (v) => `vec2<u32>(pack_f16x2(${v}.xy), pack_f16x2(${v}.zw))` : (v) => v;
  const vrow = (t) => `vc4((${t} * ${NKV}u + j) * HD4 + lane)`;
  return /* wgsl */ `
enable subgroups;
${STATE}
${BF16}
${KV16 ? F16 : ""}
@group(0) @binding(0) var<storage, read_write> qkv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> state: State;
@group(0) @binding(2) var<storage, read> qn: array<u32>;
@group(0) @binding(3) var<storage, read> kn: array<u32>;
@group(0) @binding(4) var<storage, read> cosT: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> sinT: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> kc: array<${kvType(KV16, true)}>;
@group(0) @binding(7) var<storage, read_write> vc: array<${kvType(KV16, true)}>;
${kvLoad4("kc", KV16)}
${kvLoad4("vc", KV16)}
fn w4(w: u32, v: u32) -> vec4<f32> { return vec4<f32>(bf16lo(w), bf16hi(w), bf16lo(v), bf16hi(v)); }
const EPS = ${f32(eps)};
const HD4 = ${HD4}u;   // vec4s per head
const NQ4 = ${(NH * HD) / 4}u;
const KVW4 = ${(NKV * HD) / 4}u;
const NSG = ${NSG}u;   // subgroups in the workgroup
var<workgroup> qs: array<vec4<f32>, ${HD4}>;   // q after the norm and RoPE
var<workgroup> ks: array<vec4<f32>, ${HD4}>;   // this position's k and v
var<workgroup> vs: array<vec4<f32>, ${HD4}>;
var<workgroup> sc: array<f32, ${SHORT_MAX + 1}>; // scores, then softmax weights; the last is a spare
var<workgroup> pmax: array<f32, ${NSG}>;       // one number per subgroup
var<workgroup> psum: array<f32, ${NSG}>;
var<workgroup> osum: array<vec4<f32>, ${TH}>;
@compute @workgroup_size(${TH})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(subgroup_invocation_id) lane: u32) {
  let h = wid.x;           // query head
  let j = h / ${GROUP}u;   // its KV head
  let pos = state.pos;
  let n = pos + 1u;
  let sg = li / 32u;

  // 1. Subgroup 0 normalizes and rotates q, subgroup 1 this position's k, subgroup 2 copies v.
  //    (The others repeat subgroup 2's work and throw it away, so the subgroup operations below
  //    run with every lane of the workgroup.) Lane L holds numbers 4L..4L+3 of its head, and
  //    RoPE pairs them with 4L+64.. in lane L ^ 16.
  let which = min(sg, 2u);
  let x = qkv[select(select(NQ4 + KVW4 + j * HD4, NQ4 + j * HD4, which == 1u), h * HD4, which == 0u) + lane];
  let wn = select(w4(kn[2u * lane], kn[2u * lane + 1u]), w4(qn[2u * lane], qn[2u * lane + 1u]), which == 0u);
  let c = cosT[pos * ${HD4 / 2}u + lane % 16u];
  let s = sinT[pos * ${HD4 / 2}u + lane % 16u];
  let nrm = x * (1.0 / sqrt(subgroupAdd(dot(x, x)) / ${f32(HD)} + EPS)) * wn;
  let other = subgroupShuffleXor(nrm, 16u);
  let rot = select(nrm * c - other * s, nrm * c + other * s, lane >= 16u);
  let first = h % ${GROUP}u == 0u; // writes its KV head's cache entry
  if (sg == 0u) {
    qs[lane] = rot;
  } else if (sg == 1u) {
    let k = ${round("rot")};
    ks[lane] = k;
    if (first) { kc[(pos * ${NKV}u + j) * HD4 + lane] = ${packed("k")}; }
  } else if (sg == 2u) {
    let v = ${round("x")};
    vs[lane] = v;
    if (first) { vc[(pos * ${NKV}u + j) * HD4 + lane] = ${packed("v")}; }
  }
  workgroupBarrier();

  // 2. Scores: 4 lanes per position, each a quarter of the dot product, added up by shuffles.
  //    The newest position's k comes from on-chip memory (the other head of the group may still
  //    be writing it to the cache). Every lane loads a cached row, a real one or the last one for
  //    lanes past it, and keeps the value only if it counts (see the note above the kernel).
  let qd = li % 4u;
  var qr: array<vec4<f32>, ${HD4 / 4}>;
  for (var e = 0u; e < ${HD4 / 4}u; e++) { qr[e] = qs[qd * ${HD4 / 4}u + e]; }
  var an = 0.0; // this lane's quarter of the newest position's score
  for (var e = 0u; e < ${HD4 / 4}u; e++) { an += dot(ks[qd * ${HD4 / 4}u + e], qr[e]); }
  let last = max(pos, 1u) - 1u;
  var m = -3.0e38;
  for (var t0 = 0u; t0 < n; t0 += ${TL}u) {
    let t = t0 + li / 4u;
    let kb = (min(t, last) * ${NKV}u + j) * HD4 + qd * ${HD4 / 4}u;
    var a = 0.0;
    for (var e = 0u; e < ${HD4 / 4}u; e++) { a += dot(kc4(kb + e), qr[e]); }
    a = select(select(0.0, an, t == pos), a, t < pos);
    a += subgroupShuffleXor(a, 1u);
    a += subgroupShuffleXor(a, 2u);
    a *= ${f32(1 / Math.sqrt(HD))};
    sc[min(t, ${SHORT_MAX}u)] = a; // the position's 4 lanes hold the same sum; past the end, unused
    m = select(m, max(m, a), t < n);
  }

  // 3. One softmax over all n scores: max and sum each go subgroup, then across the subgroups.
  m = subgroupMax(m);
  pmax[sg] = m; // every lane of the subgroup writes the same number
  workgroupBarrier();
  var M = pmax[0];
  for (var i = 1u; i < NSG; i++) { M = max(M, pmax[i]); }
  var l = 0.0;
  for (var t0 = 0u; t0 < n; t0 += ${TH}u) {
    let t = min(t0 + li, ${SHORT_MAX}u);
    let e = exp(sc[t] - M);
    sc[t] = e;
    l += select(0.0, e, t < n);
  }
  l = subgroupAdd(l);
  psum[sg] = l;
  workgroupBarrier();
  var total = 0.0;
  for (var i = 0u; i < NSG; i++) { total += psum[i]; }

  // 4. Weighted sum of v: subgroup g takes every ${NSG}th cached position from g, lane L numbers
  //    4L..4L+3, four loads at a time so they are all in flight together. Subgroup 0 adds the
  //    newest position from on-chip memory; then the subgroups' sums are added up.
  var t = sg;
  var o = vec4<f32>(0.0);
  while (t + ${3 * NSG}u < pos) {
    let v0 = ${vrow("t")};
    let v1 = ${vrow(`(t + ${NSG}u)`)};
    let v2 = ${vrow(`(t + ${2 * NSG}u)`)};
    let v3 = ${vrow(`(t + ${3 * NSG}u)`)};
    o += sc[t] * v0 + sc[t + ${NSG}u] * v1 + sc[t + ${2 * NSG}u] * v2 + sc[t + ${3 * NSG}u] * v3;
    t += ${4 * NSG}u;
  }
  while (t < pos) {
    o += sc[t] * ${vrow("t")};
    t += NSG;
  }
  if (sg == 0u) { o += sc[pos] * vs[lane]; }
  osum[li] = o;
  workgroupBarrier();
  if (li < HD4) {
    var r = vec4<f32>(0.0);
    for (var g = 0u; g < NSG; g++) { r += osum[g * HD4 + li]; }
    qkv[h * HD4 + li] = r / total;
  }
}`;
};

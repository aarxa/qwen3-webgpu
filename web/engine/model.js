// Qwen3 on the GPU: the same steps as ref/model.py, as a list of compute dispatches.
//
// One token = one "step": embed → 28 × (attention block, MLP block) → final norm → scores →
// pick the next token → move to the next position. All of a step's state lives on the GPU, so the
// CPU can queue many steps back to back and only reads back the token ids.

import * as K from "./kernels.js";
import { attnShortFailures, subgroupMatvecFailures } from "./selftest.js";

export const DEFAULT_OPTIONS = {
  matvec: "subgroup", // "naive" | "fast" | "subgroup": which matrix-vector kernel to use
  fused: true,      // fold norms, residual adds, SiLU and RoPE into neighbouring kernels, and
                    // run attention as two chunked passes instead of three
  gpuLoop: true,    // queue several tokens ahead instead of waiting for each one
  kvCache: true,    // keep keys/values; off = recompute the whole sequence for every token
  kv16: true,       // store the KV cache as 16-bit floats: half the bytes for attention to read.
                    // Takes effect from the next sequence (a cache can't change format halfway).
  batchPrefill: true, // run the prompt through in batches of positions (matrix × matrix kernels)
                    // instead of one position at a time. Needs subgroups; uses the KV cache.
  shortAttn: true,  // while the conversation is short, do a layer's whole attention (norms, RoPE,
                    // cache write, softmax) in one dispatch instead of three. Needs fused and subgroups.
};

const EOS = [151645, 151643];

export class Qwen3GPU {
  // gpuKind: the subgroup kernel's settings, normally picked from the GPU (kernels.js sgKind);
  // the test and bench pages can force one with ?sg=nvidia or ?sg=default.
  constructor(gpu, cfg, weights, { maxCtx = 2048, validVocab = cfg.vocab_size, gpuKind } = {}) {
    this.gpu = gpu;
    this.cfg = cfg;
    this.w = weights.buffers;
    this.format = weights.format; // "bf16", "q8" or "q4"
    this.quant = weights.format === "bf16" ? null
      : { layerBits: weights.manifest.layerBits, embedBits: weights.manifest.embedBits };
    // The subgroup kernels assume 32-thread subgroups (Apple, NVIDIA, and most others).
    this.hasSubgroups = gpu.features.has("subgroups") && gpu.info?.subgroupMinSize === 32 && gpu.info?.subgroupMaxSize === 32;
    this.gpuKind = gpuKind ?? K.sgKind(gpu.info);
    this.options = { ...DEFAULT_OPTIONS };
    if (!this.hasSubgroups) this.options.matvec = "fast";
    this._kv16 = this.options.kv16;
    const d = (this.d = {
      H: cfg.hidden_size,
      I: cfg.intermediate_size,
      NH: cfg.num_attention_heads,
      NKV: cfg.num_key_value_heads,
      HD: cfg.head_dim,
      V: cfg.vocab_size,
      L: cfg.num_hidden_layers,
      eps: cfg.rms_norm_eps,
      MAXCTX: maxCtx,
      VALID: validVocab, // ids at or above this have no token (Qwen pads its score table)
    });
    d.NQ = d.NH * d.HD;
    d.KVW = d.NKV * d.HD;
    d.GROUP = d.NH / d.NKV;
    d.NP = Math.ceil(d.V / K.ARGMAX_CHUNK);
    this.shortMax = K.SHORT_MAX; // positions below this use the one-dispatch attention (tests lower it)
    this.hasShortAttn = this.hasSubgroups; // the one-dispatch attention, until the load-time check says otherwise
    this.bindGroups = new Map();
  }

  static async create(gpu, cfg, weights, opts) {
    const m = new Qwen3GPU(gpu, cfg, weights, opts);
    if (m.hasSubgroups) await m._checkSubgroups();
    await m._init();
    return m;
  }

  // Run the subgroup kernel once at every setting this model uses and compare with the CPU (see
  // selftest.js). If any answer is wrong on this GPU, use the workgroup kernels instead: slower,
  // but right. The batched prompt goes too, since it needs the subgroup kernel for the scores.
  async _checkSubgroups() {
    const { d } = this;
    const q = this.quant;
    const lb = q ? q.layerBits : "bf16", eb = q ? q.embedBits : "bf16";
    const sg = (N, Kd, fmt, extra = {}) => ({ N, K: Kd, fmt, eps: d.eps, ...extra });
    // The same shapes as the subgroup kernels in _init. If the check itself breaks (a shader that
    // won't compile, say), that counts as a failure too.
    const failed = await subgroupMatvecFailures(this.gpu, [
      sg(d.NQ, d.H, lb), sg(d.KVW, d.H, lb), sg(d.H, d.NQ, lb), sg(d.I, d.H, lb), sg(d.H, d.I, lb), sg(d.V, d.H, eb),
      sg(d.NQ + 2 * d.KVW, d.H, lb, { norm: true }), sg(d.H, d.NQ, lb, { add: true }),
      sg(d.I, d.H, lb, { norm: true, gateUp: true }), sg(d.H, d.I, lb, { add: true }), sg(d.V, d.H, eb, { norm: true }),
    ], this.gpuKind).catch((e) => [{ error: String(e) }]);
    this.subgroupCheck = failed;
    if (failed.length) {
      console.warn("The subgroup kernel gave wrong answers on this GPU; using the workgroup kernels instead.", failed);
      this.hasSubgroups = false;
      this.hasShortAttn = false;
      this.options.matvec = "fast";
      return;
    }
    // The one-dispatch attention gets the same treatment; if it's wrong, the split one runs instead.
    const attnFailed = await attnShortFailures(this.gpu, d).catch((e) => [{ error: String(e) }]);
    this.attnCheck = attnFailed;
    if (attnFailed.length) {
      console.warn("The one-dispatch attention gave wrong answers on this GPU; using the split attention instead.", attnFailed);
      this.hasShortAttn = false;
    }
  }

  async _init() {
    const { gpu, d } = this;
    const S = GPUBufferUsage.STORAGE;
    const b = (this.b = {
      state: gpu.buffer(32, S, "state"),
      args: gpu.buffer(32, S | GPUBufferUsage.INDIRECT, "args"), // two indirect dispatch sizes
      tokens: gpu.buffer((d.MAXCTX + 1) * 4, S, "tokens"),
      x: gpu.buffer(d.H * 4, S, "x"),
      h: gpu.buffer(d.H * 4, S, "h"),
      o: gpu.buffer(d.H * 4, S, "o"),
      qkv: gpu.buffer((d.NQ + 2 * d.KVW) * 4, S, "qkv"),
      att: gpu.buffer(d.NQ * 4, S, "att"),
      gu: gpu.buffer(2 * d.I * 4, S, "gu"),
      act: gpu.buffer(d.I * 4, S, "act"),
      logits: gpu.buffer(d.V * 4, S, "logits"),
      scores: gpu.buffer(d.NH * d.MAXCTX * 4, S, "scores"),
      part: gpu.buffer(d.NH * (d.MAXCTX / K.ATTN_CHUNK) * d.HD * 4, S, "attention partial sums"),
      ml: gpu.buffer(d.NH * (d.MAXCTX / K.ATTN_CHUNK) * 8, S, "attention partial max and sum"),
      pv: gpu.buffer(d.NP * 4, S, "pv"),
      pi: gpu.buffer(d.NP * 4, S, "pi"),
      pm: gpu.buffer(d.NP * 4, S, "chunk maxima"),
      cos: gpu.buffer(d.MAXCTX * (d.HD / 2) * 4, S, "cos"),
      sin: gpu.buffer(d.MAXCTX * (d.HD / 2) * 4, S, "sin"),
      capture: gpu.buffer(d.L * d.H * 4, S, "capture"),
      kv32: null, // { kc: [per layer], vc: [per layer] }, made on first use (see _kv)
      kv16: null,
    });
    this._writeRopeTables();

    // Compile every kernel variant up front, in parallel. The matrix kernels come in a 16-bit
    // version and a quantized version; everything else is shared.
    const q = this.quant;
    const naive = (N, Kd, bits) => (q ? K.matvecNaiveQ({ N, K: Kd, BITS: bits }) : K.matvecNaive({ N, K: Kd }));
    const fast = (N, Kd, bits, extra = {}) =>
      (q ? K.matvecQ({ N, K: Kd, BITS: bits, eps: d.eps, ...extra }) : K.matvecFast({ N, K: Kd, eps: d.eps, ...extra }));
    const lb = q?.layerBits, eb = q?.embedBits;
    const specs = {
      embed: q ? K.embedQ({ H: d.H, BITS: eb }) : K.embed(d),
      rmsnormH: K.rmsnorm({ N: d.H, eps: d.eps }),
      naiveQ: naive(d.NQ, d.H, lb),
      naiveKV: naive(d.KVW, d.H, lb),
      naiveO: naive(d.H, d.NQ, lb),
      naiveUp: naive(d.I, d.H, lb),
      naiveDown: naive(d.H, d.I, lb),
      naiveLm: naive(d.V, d.H, eb),
      fastQ: fast(d.NQ, d.H, lb),
      fastKV: fast(d.KVW, d.H, lb),
      fastO: fast(d.H, d.NQ, lb),
      fastUp: fast(d.I, d.H, lb),
      fastDown: fast(d.H, d.I, lb),
      fastLm: fast(d.V, d.H, eb),
      fusedQKV: fast(d.NQ + 2 * d.KVW, d.H, lb, { norm: true }),
      fusedO: fast(d.H, d.NQ, lb, { add: true }),
      fusedGateUp: q ? K.gateUpQ({ I: d.I, K: d.H, BITS: lb, eps: d.eps }) : K.gateUpFused({ I: d.I, K: d.H, eps: d.eps }),
      fusedDown: fast(d.H, d.I, lb, { add: true }),
      fusedLm: fast(d.V, d.H, eb, { norm: true }),
      headNormRope: K.headNormRope({ HD: d.HD, eps: d.eps }),
      kvStore: K.kvStore(d),
      qkNormRopeStore: K.qkNormRopeStore(d),
      attnScores: K.attnScores(d),
      softmax: K.softmax(d),
      attnValues: K.attnValues(d),
      attnPartial: K.attnPartial(d),
      // The same five with a 16-bit cache.
      kvStore16: K.kvStore({ ...d, KV16: true }),
      qkNormRopeStore16: K.qkNormRopeStore({ ...d, KV16: true }),
      attnScores16: K.attnScores({ ...d, KV16: true }),
      attnValues16: K.attnValues({ ...d, KV16: true }),
      attnPartial16: K.attnPartial({ ...d, KV16: true }),
      attnCombine: K.attnCombine(d),
      addH: K.add({ N: d.H }),
      siluMul: K.siluMul(d),
      copyH: K.copy({ N: d.H }),
      chunkMax: K.chunkMax(d),
      argmax1: K.argmax1(d),
      lensCapture: K.lensCapture(d),
      argmax2: K.argmax2(d),
      advance: K.advance(d),
    };
    if (this.hasSubgroups) {
      const fmt = (bits) => (q ? bits : "bf16");
      const sg = (N, Kd, bits, extra = {}) => K.matvecSG({ N, K: Kd, fmt: fmt(bits), eps: d.eps, gpu: this.gpuKind, ...extra });
      Object.assign(specs, {
        subgroupQ: sg(d.NQ, d.H, lb),
        subgroupKV: sg(d.KVW, d.H, lb),
        subgroupO: sg(d.H, d.NQ, lb),
        subgroupUp: sg(d.I, d.H, lb),
        subgroupDown: sg(d.H, d.I, lb),
        subgroupLm: sg(d.V, d.H, eb),
        subgroupFusedQKV: sg(d.NQ + 2 * d.KVW, d.H, lb, { norm: true }),
        subgroupFusedO: sg(d.H, d.NQ, lb, { add: true }),
        subgroupFusedGateUp: sg(d.I, d.H, lb, { norm: true, gateUp: true }),
        subgroupFusedDown: sg(d.H, d.I, lb, { add: true }),
        subgroupFusedLm: sg(d.V, d.H, eb, { norm: true }),
        attnShort: K.attnShort(d),
        attnShort16: K.attnShort({ ...d, KV16: true }),
      });
      // The batched prefill (its attention kernel uses subgroups too).
      const mm = (N, Kd, add = false) => K.matmul({ N, K: Kd, fmt: fmt(lb), add });
      Object.assign(specs, {
        preEmbed: K.embedRows({ H: d.H, fmt: fmt(eb) }),
        preNorm: K.rmsnormRows({ N: d.H, eps: d.eps }),
        preQKV: mm(d.NQ + 2 * d.KVW, d.H),
        preRope: K.qkNormRopeStore({ ...d, ROWS: true }),
        preRope16: K.qkNormRopeStore({ ...d, ROWS: true, KV16: true }),
        preAttn: K.attnPrefill(d),
        preAttn16: K.attnPrefill({ ...d, KV16: true }),
        preO: mm(d.H, d.NQ, true),
        preGateUp: mm(2 * d.I, d.H),
        preSilu: K.siluMulRows(d),
        preDown: mm(d.H, d.I, true),
        preLast: K.copyLastRow({ N: d.H }),
      });
    }
    const names = Object.keys(specs);
    const pipes = await Promise.all(names.map((n) => gpu.pipeline(`${this.format}:${n}`, specs[n])));
    this.p = Object.fromEntries(names.map((n, i) => [n, pipes[i]]));
  }

  // cos/sin of every (position, frequency) pair, computed once on the CPU in float32 like ref/layers.py.
  _writeRopeTables() {
    const { HD, MAXCTX } = this.d;
    const half = HD / 2;
    const theta = Math.fround(this.cfg.rope_theta);
    const cos = new Float32Array(MAXCTX * half);
    const sin = new Float32Array(MAXCTX * half);
    for (let i = 0; i < half; i++) {
      const e = Math.fround(Math.fround(2 * i) / Math.fround(HD));
      const inv = Math.fround(1 / Math.fround(Math.pow(theta, e)));
      for (let p = 0; p < MAXCTX; p++) {
        const a = Math.fround(p * inv);
        cos[p * half + i] = Math.cos(a);
        sin[p * half + i] = Math.sin(a);
      }
    }
    this.gpu.write(this.b.cos, cos);
    this.gpu.write(this.b.sin, sin);
  }

  // The KV cache buffers for one storage format, made the first time that format is used:
  // 28 layers × (keys, values) × MAXCTX positions × 1,024 numbers, at 4 or 2 bytes each.
  _kv(kv16) {
    const name = kv16 ? "kv16" : "kv32";
    if (!this.b[name]) {
      const { d, gpu } = this;
      const bytes = d.MAXCTX * d.KVW * (kv16 ? 2 : 4);
      const mk = (what, l) => gpu.buffer(bytes, GPUBufferUsage.STORAGE, `${what} cache ${l} (${kv16 ? 16 : 32}-bit)`);
      this.b[name] = { kc: Array.from({ length: d.L }, (_, l) => mk("k", l)), vc: Array.from({ length: d.L }, (_, l) => mk("v", l)) };
    }
    return this.b[name];
  }

  setOptions(opts) {
    Object.assign(this.options, opts);
    if (this.options.matvec === "subgroup" && !this.hasSubgroups) this.options.matvec = "fast";
    // (Each setup's list of dispatches is built once and cached in _steps.)
    if (this.options.matvec === "naive") this.options.fused = false; // fusion is built on the tuned kernel
  }

  // A bind group connects a kernel's numbered inputs to actual buffers. They never change, so
  // each one is made once and cached.
  _bg(key, pipe, entries) {
    let bg = this.bindGroups.get(key);
    if (!bg) {
      bg = this.gpu.bindGroup(pipe, entries, key);
      this.bindGroups.set(key, bg);
    }
    return bg;
  }

  // One dispatch, recorded as data: which kernel, which buffers, how many workgroups, and which
  // job it belongs to (for the profiler). A step is a fixed list of these, built once per setup.
  _op(ops, group, name, key, entries, x, y = 1) {
    const pipe = this.p[name];
    ops.push({ group, pipe, bg: this._bg(`${name}:${key}`, pipe, entries), x, y });
  }

  // Bind entries for rows r0 .. r0+n of a weight matrix with K columns. A 16-bit matrix is one
  // buffer; a quantized one is two (the small numbers, and the scales).
  _mat(key, Kd, r0, n, bits) {
    const sub = (buffer, offset, size) => ({ buffer, offset, size });
    const w = this.w;
    if (!this.quant) return [sub(w[key], r0 * Kd * 2, n * Kd * 2)];
    return [
      sub(w[key + ".q"], (r0 * Kd * bits) / 8, (n * Kd * bits) / 8),
      sub(w[key + ".s"], (r0 * Kd) / 16, (n * Kd) / 16), // one 2-byte scale per 32 weights
    ];
  }

  // Record one token's worth of work into a compute pass.
  _encodeStep(pass, flags) {
    this._encodeOps(pass, this._steps(flags));
  }

  // T: the batch size, for prefill ops whose dispatch size is a function of it.
  _encodeOps(pass, ops, T = 0) {
    const size = (v) => (typeof v === "function" ? v(T) : v);
    for (const op of ops) {
      pass.setPipeline(op.pipe);
      pass.setBindGroup(0, op.bg);
      if (op.indirect) pass.dispatchWorkgroupsIndirect(op.indirect, op.indirectOffset || 0);
      else pass.dispatchWorkgroups(size(op.x), size(op.y));
    }
  }

  // body: false leaves out the embedding and the layers, for the step that picks the first new
  // token after a batched prefill (which has already left the last position's hidden state in x).
  // pos: the position this step works on, when the caller knows it (it picks the attention kernel).
  _steps({ head, capture = false, body = true, pos }) {
    const o = this.options;
    const short = this._short(pos);
    const key = `${o.matvec}|${o.fused}|${o.lens}|${this._kv16}|${head}|${capture}|${body}|${short}`;
    if (!this._stepCache) this._stepCache = new Map();
    if (!this._stepCache.has(key)) this._stepCache.set(key, this._buildStep({ head, capture, body, short }));
    return this._stepCache.get(key);
  }

  // Whether the step at position `pos` can use the one-dispatch attention.
  _short(pos) {
    const o = this.options;
    return !!(o.shortAttn && o.fused && !o.lens && this.hasShortAttn && pos !== undefined && pos < this.shortMax);
  }

  _buildStep({ head, capture, body = true, short = false }) {
    const ops = [];
    const { d, b, w, p } = this;
    const { fused, lens } = this.options;
    const chunked = fused && !lens; // recording attention needs the three-kernel version's scores
    const mv = this.options.matvec;
    const perWg = this.quant ? K.Q_ROWS_PER_WG : K.matvecRowsPerWorkgroup;
    const fmt = (bits) => (this.quant ? bits : "bf16");
    // Workgroups needed for a matrix with n output rows.
    const rows = (n, bits = this.quant?.layerBits, gateUp = false, Kd = d.H) =>
      mv === "naive" ? Math.ceil(n / 64) : mv === "subgroup" ? n / K.sgRowsPerWorkgroup(n, fmt(bits), gateUp, this.gpuKind, Kd) : n / perWg;
    const F = mv === "subgroup" ? "subgroupFused" : "fused"; // fused kernels: the tuned or the subgroup kind
    const kv16 = this._kv16;          // fixed for the whole sequence by _setState
    const C = kv16 ? "16" : "";       // suffix of the kernels that touch the cache
    const cache = this._kv(kv16);
    const sub = (buffer, offset, size) => ({ buffer, offset, size });
    const lb = this.quant?.layerBits, eb = this.quant?.embedBits;
    const QKV = d.NQ + 2 * d.KVW;

    const embedW = this.quant ? [w["embed.q"], w["embed.s"]] : [w.embed];
    const embedThreads = this.quant ? (d.H * eb) / 32 : d.H / 2;
    if (body) this._op(ops, "embedding lookup", "embed", "", [...embedW, b.tokens, b.state, b.x], Math.ceil(embedThreads / 256));

    for (let l = 0; l < (body ? d.L : 0); l++) {
      const L = `L${l}.`;
      const kc = cache.kc[l], vc = cache.vc[l];

      // ---- attention block ----
      if (fused && short) {
        // Everything from the norms to the weighted sum in one dispatch; the result lands over q.
        this._op(ops, "q, k, v projections", F + "QKV", l, [...this._mat(L + "qkv", d.H, 0, QKV, lb), b.x, b.qkv, w[L + "norm1"]], rows(QKV));
        this._op(ops, "attention", "attnShort" + C, l, [b.qkv, b.state, w[L + "q_norm"], w[L + "k_norm"], b.cos, b.sin, kc, vc], d.NH);
      } else if (fused) {
        this._op(ops, "q, k, v projections", F + "QKV", l, [...this._mat(L + "qkv", d.H, 0, QKV, lb), b.x, b.qkv, w[L + "norm1"]], rows(QKV));
        this._op(ops, "q/k norm, RoPE, cache write", "qkNormRopeStore" + C, l, [b.qkv, b.state, w[L + "q_norm"], w[L + "k_norm"], b.cos, b.sin, kc, vc], d.NH + 2 * d.NKV);
      } else {
        this._op(ops, "norms", "rmsnormH", `${l}a`, [b.x, w[L + "norm1"], b.h], 1);
        this._op(ops, "q, k, v projections", mv + "Q", `${l}q`, [...this._mat(L + "qkv", d.H, 0, d.NQ, lb), b.h, sub(b.qkv, 0, d.NQ * 4)], rows(d.NQ));
        this._op(ops, "q, k, v projections", mv + "KV", `${l}k`, [...this._mat(L + "qkv", d.H, d.NQ, d.KVW, lb), b.h, sub(b.qkv, d.NQ * 4, d.KVW * 4)], rows(d.KVW));
        this._op(ops, "q, k, v projections", mv + "KV", `${l}v`, [...this._mat(L + "qkv", d.H, d.NQ + d.KVW, d.KVW, lb), b.h, sub(b.qkv, (d.NQ + d.KVW) * 4, d.KVW * 4)], rows(d.KVW));
        this._op(ops, "q/k norm, RoPE, cache write", "headNormRope", `${l}q`, [sub(b.qkv, 0, d.NQ * 4), w[L + "q_norm"], b.state, b.cos, b.sin], d.NH);
        this._op(ops, "q/k norm, RoPE, cache write", "headNormRope", `${l}k`, [sub(b.qkv, d.NQ * 4, d.KVW * 4), w[L + "k_norm"], b.state, b.cos, b.sin], d.NKV);
        this._op(ops, "q/k norm, RoPE, cache write", "kvStore" + C, l, [b.qkv, b.state, kc, vc], Math.ceil(d.KVW / 256));
      }
      // Attention: the number of positions grows every token, so this dispatch's size is read
      // from a GPU buffer that the previous step's `advance` kernel filled in.
      if (short) {
        // (done above)
      } else if (chunked) {
        ops.push({ group: "attention", pipe: p["attnPartial" + C], indirect: b.args, indirectOffset: 16,
          bg: this._bg(`attnPartial${C}:${l}`, p["attnPartial" + C], [b.qkv, kc, vc, b.state, b.part, b.ml]) });
        this._op(ops, "attention", "attnCombine", "", [b.part, b.ml, b.state, b.att], d.NH);
      } else {
        ops.push({ group: "attention", pipe: p["attnScores" + C], indirect: b.args,
          bg: this._bg(`attnScores${C}:${l}`, p["attnScores" + C], [b.qkv, kc, b.state, b.scores]) });
        this._op(ops, "attention", "softmax", "", [b.state, b.scores], d.NH);
        this._op(ops, "attention", "attnValues" + C, l, [b.state, b.scores, vc, b.att], d.NH);
        if (lens) {
          const per = K.lensSize(K.LENS_MAX) * 4;
          this._op(ops, "attention record", "lensCapture", l, [b.state, b.scores, sub(b.lens, l * per, per)], 1);
        }
      }
      if (fused) {
        const att = short ? sub(b.qkv, 0, d.NQ * 4) : b.att;
        this._op(ops, "output projection", F + "O", short ? `${l}s` : l, [...this._mat(L + "o", d.NQ, 0, d.H, lb), att, b.x], rows(d.H, lb, false, d.NQ));
      } else {
        this._op(ops, "output projection", mv + "O", l, [...this._mat(L + "o", d.NQ, 0, d.H, lb), b.att, b.o], rows(d.H, lb, false, d.NQ));
        this._op(ops, "residual adds", "addH", "o", [b.x, b.o], Math.ceil(d.H / 256));
      }

      // ---- MLP block ----
      if (fused) {
        this._op(ops, "MLP gate and up", F + "GateUp", l, [...this._mat(L + "gateup", d.H, 0, 2 * d.I, lb), b.x, b.act, w[L + "norm2"]], rows(d.I, lb, true));
        this._op(ops, "MLP down", F + "Down", l, [...this._mat(L + "down", d.I, 0, d.H, lb), b.act, b.x], rows(d.H, lb, false, d.I));
      } else {
        this._op(ops, "norms", "rmsnormH", `${l}b`, [b.x, w[L + "norm2"], b.h], 1);
        this._op(ops, "MLP gate and up", mv + "Up", `${l}g`, [...this._mat(L + "gateup", d.H, 0, d.I, lb), b.h, sub(b.gu, 0, d.I * 4)], rows(d.I));
        this._op(ops, "MLP gate and up", mv + "Up", `${l}u`, [...this._mat(L + "gateup", d.H, d.I, d.I, lb), b.h, sub(b.gu, d.I * 4, d.I * 4)], rows(d.I));
        this._op(ops, "MLP gate and up", "siluMul", "", [b.gu, b.act], Math.ceil(d.I / 256));
        this._op(ops, "MLP down", mv + "Down", l, [...this._mat(L + "down", d.I, 0, d.H, lb), b.act, b.o], rows(d.H, lb, false, d.I));
        this._op(ops, "residual adds", "addH", "o", [b.x, b.o], Math.ceil(d.H / 256));
      }

      if (capture) this._op(ops, "debug capture", "copyH", `cap${l}`, [b.x, sub(b.capture, l * d.H * 4, d.H * 4)], Math.ceil(d.H / 256));
    }

    if (head) {
      const lm = this._mat("embed", d.H, 0, d.V, eb);
      if (fused) {
        this._op(ops, "output scores", F + "Lm", "", [...lm, b.x, b.logits, w.final_norm], rows(d.V, eb));
      } else {
        this._op(ops, "norms", "rmsnormH", "final", [b.x, w.final_norm, b.h], 1);
        this._op(ops, "output scores", mv + "Lm", "", [...lm, b.h, b.logits], rows(d.V, eb));
      }
      this._op(ops, "pick next token", "chunkMax", "", [b.logits, b.pm], d.NP);
      this._op(ops, "pick next token", "argmax1", "", [b.logits, b.state, b.pv, b.pi, b.pm], d.NP);
      this._op(ops, "pick next token", "argmax2", "", [b.pv, b.pi, b.state, b.tokens], 1);
    }
    this._op(ops, "next position", "advance", "", [b.state, b.args], 1);
    return ops;
  }

  // Set the GPU's position counter (and the matching attention dispatch size). Every sequence
  // starts here, so this is also where the KV cache format is fixed for it.
  _setState(pos, promptLen, temperature, seed, minP = 0) {
    this._kv16 = !!this.options.kv16;
    const buf = new ArrayBuffer(32);
    const v = new DataView(buf);
    v.setUint32(0, pos, true);
    v.setUint32(4, promptLen, true);
    v.setFloat32(8, temperature, true);
    v.setUint32(12, seed >>> 0, true);
    v.setFloat32(16, minP, true);
    this.gpu.write(this.b.state, buf);
    const n = pos + 1, NKV = this.d.NKV;
    this.gpu.write(this.b.args, new Uint32Array([NKV, Math.ceil(n / 64), 1, 0, NKV, Math.ceil(n / K.ATTN_CHUNK), 1, 0]));
  }

  // Queue `steps` (a list of {head, capture}) as one command buffer, then copy `count` token ids
  // starting at `from` back to the CPU. Returns a promise of those ids.
  _submit(steps, from, count) {
    const { device } = this.gpu;
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const s of steps) this._encodeStep(pass, s);
    pass.end();
    let staging = null;
    if (count > 0) {
      staging = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(this.b.tokens, from * 4, staging, 0, count * 4);
    }
    device.queue.submit([enc.finish()]);
    if (!staging) return device.queue.onSubmittedWorkDone().then(() => []);
    return staging.mapAsync(GPUMapMode.READ).then(() => {
      const ids = Array.from(new Uint32Array(staging.getMappedRange().slice(0)));
      staging.unmap();
      staging.destroy();
      return ids;
    });
  }

  _prefillSteps(n, capture = false) {
    return Array.from({ length: n }, (_, i) => ({ head: i === n - 1, capture: capture && i === n - 1, pos: i }));
  }

  // ---- Batched prefill ----

  _batched() {
    const o = this.options;
    return o.batchPrefill && o.kvCache && !o.lens && this.hasSubgroups;
  }

  // Buffers for one batch: every activation gets one row per position.
  _pre() {
    if (!this.b.pre) {
      const { gpu, d } = this;
      const T = K.PREFILL_BATCH, S = GPUBufferUsage.STORAGE;
      this.b.pre = {
        batch: gpu.buffer(16, S, "prefill batch"),
        x: gpu.buffer(T * d.H * 4, S, "prefill x"),
        xn: gpu.buffer(T * d.H * 4, S, "prefill normed x"),
        qkv: gpu.buffer(T * (d.NQ + 2 * d.KVW) * 4, S, "prefill qkv"),
        att: gpu.buffer(T * d.NQ * 4, S, "prefill attention"),
        gu: gpu.buffer(T * 2 * d.I * 4, S, "prefill gate/up"),
        act: gpu.buffer(T * d.I * 4, S, "prefill activation"),
      };
    }
    return this.b.pre;
  }

  // The dispatches for one batch. Sizes that depend on the batch size T are functions of it.
  _prefillOps(capture) {
    const key = `prefill|${this._kv16}|${capture}`;
    if (!this._stepCache) this._stepCache = new Map();
    if (this._stepCache.has(key)) return this._stepCache.get(key);
    const ops = [];
    const { d, b, w } = this;
    const pre = this._pre();
    const C = this._kv16 ? "16" : "";
    const cache = this._kv(this._kv16);
    const lb = this.quant?.layerBits, eb = this.quant?.embedBits;
    const QKV = d.NQ + 2 * d.KVW;
    const sub = (buffer, offset, size) => ({ buffer, offset, size });
    const perT = (T) => T;
    const tiles = (T) => Math.ceil(T / K.MM_TILE);

    const embedW = this.quant ? [w["embed.q"], w["embed.s"]] : [w.embed];
    const perWord = this.quant ? 32 / eb : 2;
    this._op(ops, "embedding lookup", "preEmbed", "", [...embedW, b.tokens, pre.batch, pre.x], Math.ceil(d.H / perWord / 256), perT);
    for (let l = 0; l < d.L; l++) {
      const L = `L${l}.`;
      const kc = cache.kc[l], vc = cache.vc[l];
      this._op(ops, "norms", "preNorm", `${l}a`, [pre.x, w[L + "norm1"], pre.xn, pre.batch], perT);
      this._op(ops, "q, k, v projections", "preQKV", l, [...this._mat(L + "qkv", d.H, 0, QKV, lb), pre.xn, pre.qkv, pre.batch], QKV / K.MM_TILE, tiles);
      this._op(ops, "q/k norm, RoPE, cache write", "preRope" + C, l, [pre.qkv, pre.batch, w[L + "q_norm"], w[L + "k_norm"], b.cos, b.sin, kc, vc], d.NH + 2 * d.NKV, perT);
      this._op(ops, "attention", "preAttn" + C, l, [pre.qkv, kc, vc, pre.batch, pre.att], perT, d.NKV);
      this._op(ops, "output projection", "preO", l, [...this._mat(L + "o", d.NQ, 0, d.H, lb), pre.att, pre.x, pre.batch], d.H / K.MM_TILE, tiles);
      this._op(ops, "norms", "preNorm", `${l}b`, [pre.x, w[L + "norm2"], pre.xn, pre.batch], perT);
      this._op(ops, "MLP gate and up", "preGateUp", l, [...this._mat(L + "gateup", d.H, 0, 2 * d.I, lb), pre.xn, pre.gu, pre.batch], (2 * d.I) / K.MM_TILE, tiles);
      this._op(ops, "MLP gate and up", "preSilu", "", [pre.gu, pre.act, pre.batch], Math.ceil(d.I / 256), perT);
      this._op(ops, "MLP down", "preDown", l, [...this._mat(L + "down", d.I, 0, d.H, lb), pre.act, pre.x, pre.batch], d.H / K.MM_TILE, tiles);
      if (capture) this._op(ops, "debug capture", "preLast", `cap${l}`, [pre.x, pre.batch, sub(b.capture, l * d.H * 4, d.H * 4)], Math.ceil(d.H / 256));
    }
    // The last position's hidden state goes where the single-token step expects it.
    this._op(ops, "copy last row", "preLast", "x", [pre.x, pre.batch, b.x], Math.ceil(d.H / 256));
    this._stepCache.set(key, ops);
    return ops;
  }

  // Queue the prompt (already in b.tokens) in batches, then the step that picks the first new
  // token. Returns a promise of that token. Each batch is its own command buffer, so no single
  // GPU job runs for seconds, and the batch buffer is rewritten between them (writeBuffer and
  // submit run in queue order, so each batch sees its own numbers).
  _prefillBatched(P, { temperature = 0, seed = 0, minP = 0, capture = false } = {}) {
    const { device } = this.gpu;
    const pre = this._pre();
    const ops = this._prefillOps(capture);
    for (let p0 = 0; p0 < P; p0 += K.PREFILL_BATCH) {
      const T = Math.min(K.PREFILL_BATCH, P - p0);
      this.gpu.write(pre.batch, new Uint32Array([p0, T, 0, 0]));
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      this._encodeOps(pass, ops, T);
      pass.end();
      device.queue.submit([enc.finish()]);
    }
    this._setState(P - 1, P, temperature, seed, minP);
    return this._submit([{ head: true, body: false }], P, 1);
  }

  // Run a prompt and return what the tests compare: the hidden state after every layer at the
  // last position, and the scores for the next token.
  async debugPrefill(promptIds) {
    const n = promptIds.length;
    this._setState(0, n, 0, 0);
    this.gpu.write(this.b.tokens, new Uint32Array(promptIds));
    if (this._batched()) await this._prefillBatched(n, { capture: true });
    else await this._submit(this._prefillSteps(n, true), n, 1);
    const layers = await this.gpu.read(this.b.capture, this.d.L * this.d.H * 4);
    const logits = await this.gpu.read(this.b.logits, this.d.V * 4);
    return { layers, logits };
  }

  // Run `ids` through the model (no generating) while recording, for every layer and position,
  // how much attention that position paid to each earlier one (averaged over heads).
  // Returns { n, layers: [Float32Array per layer] }; row p of a layer starts at p(p + 1)/2.
  async recordAttention(ids) {
    const { gpu, d } = this;
    const n = Math.min(ids.length, K.LENS_MAX);
    const per = K.lensSize(K.LENS_MAX) * 4;
    if (!this.b.lens) this.b.lens = gpu.buffer(d.L * per, GPUBufferUsage.STORAGE, "attention record");
    const was = this.options.lens;
    this.options.lens = true;
    try {
      this._setState(0, n, 0, 0);
      gpu.write(this.b.tokens, new Uint32Array(ids.slice(0, n)));
      const steps = Array.from({ length: n }, () => ({ head: false }));
      for (let i = 0; i < n; i += 64) await this._submit(steps.slice(i, i + 64), 0, 0);
    } finally {
      this.options.lens = was;
    }
    const used = K.lensSize(n) * 4;
    const staging = gpu.device.createBuffer({ size: d.L * used, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = gpu.device.createCommandEncoder();
    for (let l = 0; l < d.L; l++) enc.copyBufferToBuffer(this.b.lens, l * per, staging, l * used, used);
    gpu.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    staging.destroy();
    const layers = Array.from({ length: d.L }, (_, l) => all.subarray((l * used) / 4, ((l + 1) * used) / 4));
    return { n, layers };
  }

  // Free all GPU memory (the weights included), e.g. before loading another weight format.
  destroy() {
    for (const v of Object.values(this.b)) {
      const bufs = v?.kc ? [...v.kc, ...v.vc] : v && !(v instanceof GPUBuffer) ? Object.values(v) : [v];
      for (const buf of bufs) buf?.destroy?.();
    }
    for (const buf of Object.values(this.w)) buf.destroy();
    this.bindGroups.clear();
    this._stepCache?.clear();
  }

  // Where does a token's time go? Time each job's kernels on their own, many times over, with
  // GPU timestamps (or the wall clock if the GPU has none), at a given context length.
  async profile({ contextLength = 128, minDispatches = 3000 } = {}) {
    this._kv16 = !!this.options.kv16;
    const ops = this._steps({ head: true, pos: contextLength - 1 });
    const groups = new Map();
    for (const op of ops) {
      if (!groups.has(op.group)) groups.set(op.group, []);
      groups.get(op.group).push(op);
    }
    const time = async (list) => {
      const reps = Math.max(10, Math.ceil(minDispatches / list.length));
      this._setState(contextLength - 1, 0, 0, 1);
      await this._timeOps(list, 1); // warm-up
      this._setState(contextLength - 1, 0, 0, 1);
      return (await this._timeOps(list, reps)) / reps;
    };
    const out = [];
    for (const [group, list] of groups) out.push({ group, ms: await time(list), dispatches: list.length });
    const stepMs = await time(ops);
    return { stepMs, dispatches: ops.length, groups: out, contextLength, kv16: this._kv16 };
  }

  // The same for one batch of the batched prefill: T positions from position 0 (the cache contents
  // don't matter for timing). Each job's dispatches are timed on their own, then the whole batch.
  async profilePrefill({ T = K.PREFILL_BATCH, minDispatches = 600 } = {}) {
    this._kv16 = !!this.options.kv16;
    const ops = this._prefillOps(false);
    this.gpu.write(this._pre().batch, new Uint32Array([0, T, 0, 0]));
    const groups = new Map();
    for (const op of ops) {
      if (!groups.has(op.group)) groups.set(op.group, []);
      groups.get(op.group).push(op);
    }
    const time = async (list) => {
      const reps = Math.max(3, Math.ceil(minDispatches / list.length));
      await this._timeOps(list, 1, T); // warm-up
      return (await this._timeOps(list, reps, T)) / reps;
    };
    const out = [];
    for (const [group, list] of groups) out.push({ group, ms: await time(list), dispatches: list.length });
    return { batchMs: await time(ops), positions: T, dispatches: ops.length, groups: out, kv16: this._kv16 };
  }

  async _timeOps(list, reps, T = 0) {
    const { device, features } = this.gpu;
    const ts = features.has("timestamp-query");
    const enc = device.createCommandEncoder();
    let qs, resolve, staging;
    if (ts) {
      qs = device.createQuerySet({ type: "timestamp", count: 2 });
      resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      staging = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const pass = enc.beginComputePass(ts ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
    for (let r = 0; r < reps; r++) this._encodeOps(pass, list, T);
    pass.end();
    if (ts) {
      enc.resolveQuerySet(qs, 0, 2, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, staging, 0, 16);
    }
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    if (!ts) {
      await device.queue.onSubmittedWorkDone();
      return performance.now() - t0;
    }
    await staging.mapAsync(GPUMapMode.READ);
    const [a, b] = new BigUint64Array(staging.getMappedRange());
    const ms = Number(b - a) / 1e6;
    staging.unmap();
    [qs, resolve, staging].forEach((x) => x.destroy());
    return ms;
  }

  // Generate text. Yields {id, ...timing} for each new token.
  async *generate(promptIds, { maxNewTokens = 256, temperature = 0, minP = 0, seed = 1, stopIds = EOS, signal } = {}) {
    const P = promptIds.length;
    const limit = Math.min(maxNewTokens, this.d.MAXCTX - P - 1);
    if (limit <= 0) return;
    const { gpuLoop, kvCache } = this.options;
    this._setState(0, P, temperature, seed, minP);
    this.gpu.write(this.b.tokens, new Uint32Array(promptIds));

    const t0 = performance.now();
    let firstAt = 0;
    let produced = 0;
    const stats = () => {
      const now = performance.now();
      return {
        prefillMs: firstAt - t0,
        decodeTokens: produced - 1,
        decodeMs: now - firstAt,
        tokensPerSecond: produced > 1 ? ((produced - 1) * 1000) / (now - firstAt) : 0,
      };
    };

    if (!kvCache) {
      // No cache: every new token reruns the whole sequence from position 0.
      for (let i = 0; i < limit; i++) {
        if (signal?.aborted) return;
        this._setState(0, P, temperature, seed, minP);
        const [id] = await this._submit(this._prefillSteps(P + i), P + i, 1);
        if (i === 0) firstAt = performance.now();
        if (stopIds.includes(id)) return;
        produced++;
        yield { id, ...stats() };
      }
      return;
    }

    // With the cache: run the prompt once, then one step per new token. With gpuLoop on, several
    // batches are queued ahead so the GPU never waits for the CPU to read a token back.
    const batch = gpuLoop ? 4 : 1;
    const depth = gpuLoop ? 3 : 1;
    const pending = [];
    if (this._batched()) {
      pending.push(this._prefillBatched(P, { temperature, seed, minP }));
    } else {
      // One position at a time, in slices of 64 positions, so no single GPU job runs for seconds.
      const pre = this._prefillSteps(P);
      for (let i = 0; i + 64 < P; i += 64) this._submit(pre.slice(i, i + 64), 0, 0);
      pending.push(this._submit(pre.slice(Math.floor((P - 1) / 64) * 64), P, 1));
    }
    let scheduled = 1;
    while (true) {
      while (pending.length < depth && scheduled < limit) {
        const n = Math.min(batch, limit - scheduled);
        // Step i of this batch works on position P + scheduled + i - 1 (and writes the token after it).
        const first = P + scheduled - 1;
        pending.push(this._submit(Array.from({ length: n }, (_, i) => ({ head: true, pos: first + i })), P + scheduled, n));
        scheduled += n;
      }
      if (!pending.length) return;
      const ids = await pending.shift();
      for (const id of ids) {
        if (!firstAt) firstAt = performance.now();
        if (stopIds.includes(id) || signal?.aborted) return;
        produced++;
        yield { id, ...stats() };
      }
    }
  }
}

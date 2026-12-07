// Loading weights straight from the download into GPU memory.
//
// Two formats:
//   - the original model.safetensors (16-bit bf16 weights, 1.5 GB), parsed by hand exactly like
//     ref/weights.py does, and
//   - our own 8-bit and 4-bit formats (made by tools/export_quant.py): a manifest.json plus one
//     weights.bin that is simply every GPU buffer's bytes, one after another.
//
// Some matrices are packed together into one GPU buffer so a single kernel can read them:
//   qkv    = q_proj, k_proj and v_proj stacked (2,048 + 1,024 + 1,024 rows)
//   gateup = gate_proj and up_proj stacked (3,072 + 3,072 rows)

import { ByteStream, fetchCached } from "./stream.js";

// Where each safetensors tensor goes: GPU buffer name, byte offset inside it, and that buffer's size.
export function bf16Plan(cfg) {
  const H = cfg.hidden_size, I = cfg.intermediate_size, hd = cfg.head_dim;
  const nq = cfg.num_attention_heads * hd, nkv = cfg.num_key_value_heads * hd;
  const plan = new Map();
  const put = (name, key, offset, size) => plan.set(name, { key, offset, size });
  put("model.embed_tokens.weight", "embed", 0, cfg.vocab_size * H * 2);
  put("model.norm.weight", "final_norm", 0, H * 2);
  for (let i = 0; i < cfg.num_hidden_layers; i++) {
    const p = `model.layers.${i}.`, L = `L${i}.`;
    const qkvSize = (nq + 2 * nkv) * H * 2;
    put(p + "self_attn.q_proj.weight", L + "qkv", 0, qkvSize);
    put(p + "self_attn.k_proj.weight", L + "qkv", nq * H * 2, qkvSize);
    put(p + "self_attn.v_proj.weight", L + "qkv", (nq + nkv) * H * 2, qkvSize);
    put(p + "self_attn.o_proj.weight", L + "o", 0, H * nq * 2);
    put(p + "self_attn.q_norm.weight", L + "q_norm", 0, hd * 2);
    put(p + "self_attn.k_norm.weight", L + "k_norm", 0, hd * 2);
    put(p + "input_layernorm.weight", L + "norm1", 0, H * 2);
    put(p + "post_attention_layernorm.weight", L + "norm2", 0, H * 2);
    put(p + "mlp.gate_proj.weight", L + "gateup", 0, 2 * I * H * 2);
    put(p + "mlp.up_proj.weight", L + "gateup", I * H * 2, 2 * I * H * 2);
    put(p + "mlp.down_proj.weight", L + "down", 0, H * I * 2);
  }
  // lm_head.weight is left out on purpose: Qwen3-0.6B's output table is identical to the
  // embedding table, so the engine uses "embed" for both and saves 311 MB of GPU memory.
  return plan;
}

// Create a GPU buffer for each plan key the first time a tensor for it arrives. It starts
// "mapped": the CPU can write straight into it. Once all its parts have arrived, unmap it,
// which hands it to the GPU.
class BufferFiller {
  constructor(device, plan) {
    this.device = device;
    this.buffers = {};
    this.mapped = {};
    this.remaining = {};
    for (const { key } of plan.values()) this.remaining[key] = (this.remaining[key] || 0) + 1;
  }

  target(key, size) {
    if (!this.buffers[key]) {
      const buf = this.device.createBuffer({
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
        label: key,
      });
      this.buffers[key] = buf;
      this.mapped[key] = new Uint8Array(buf.getMappedRange());
    }
    return this.mapped[key];
  }

  done(key) {
    if (--this.remaining[key] === 0) {
      this.buffers[key].unmap();
      delete this.mapped[key];
    }
  }
}

// onProgress(bytesSoFar, totalBytes, fromCache). Pass { useCache: false } to skip the browser cache.
export async function loadSafetensors(device, url, cfg, onProgress, { useCache = true } = {}) {
  const { response: res, fromCache, stored } = await fetchCached(url, { useCache });
  if (!res.ok) throw new Error(`Couldn't download ${url} (${res.status})`);
  const s = new ByteStream(res, (n, total) => onProgress?.(n, total, fromCache));

  // 8 bytes of header length, then the JSON header (see lesson 01).
  const lenBytes = await s.read(8);
  const headerLen = Number(new DataView(lenBytes.buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(await s.read(headerLen)));
  delete header.__metadata__;

  const plan = bf16Plan(cfg);
  const filler = new BufferFiller(device, plan);
  // Walk the tensors in the order their bytes appear in the file.
  const order = Object.entries(header).sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
  let at = 0;
  for (const [name, info] of order) {
    const [start, end] = info.data_offsets;
    if (start > at) await s.skip(start - at);
    const dest = plan.get(name);
    if (!dest) {
      await s.skip(end - start);
    } else {
      if (info.dtype !== "BF16") throw new Error(`${name}: expected BF16, found ${info.dtype}`);
      const mem = filler.target(dest.key, dest.size);
      await s.readInto(mem.subarray(dest.offset, dest.offset + (end - start)));
      filler.done(dest.key);
    }
    at = end;
  }
  // Read to the end even when the last tensors aren't needed, so the cached copy is complete.
  if (!fromCache) await s.drain();
  s.cancel();
  return { format: "bf16", buffers: filler.buffers, fromCache, stored };
}

export async function loadQuantized(device, baseUrl, onProgress, { useCache = true } = {}) {
  const manifest = await (await fetch(`${baseUrl}/manifest.json`, { cache: "no-cache" })).json();
  const expectedBytes = manifest.buffers.reduce((a, b) => a + b.size, 0);
  const { response: res, fromCache, stored } = await fetchCached(`${baseUrl}/weights.bin`, { expectedBytes, useCache });
  if (!res.ok) throw new Error(`Couldn't download ${baseUrl}/weights.bin (${res.status})`);
  const s = new ByteStream(res, (n, total) => onProgress?.(n, total, fromCache));
  const buffers = {};
  for (const { key, size } of manifest.buffers) {
    const buf = device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
      label: key,
    });
    await s.readInto(new Uint8Array(buf.getMappedRange()));
    buf.unmap();
    buffers[key] = buf;
  }
  s.cancel();
  return { format: manifest.format, buffers, manifest, fromCache, stored };
}

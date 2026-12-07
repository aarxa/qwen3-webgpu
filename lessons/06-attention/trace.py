#!/usr/bin/env python3
"""Attention and the KV cache on real numbers: layer 0 of the chat prompt, then the whole model.

Run from the project folder:
    python3 lessons/06-attention/trace.py
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ref.layers import KVCache, apply_rope, attention, linear, rms_norm, rope_tables, softmax  # noqa: E402
from ref.model import Qwen3  # noqa: E402
from ref.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

tok = load_tokenizer()
ids = tok.encode(chat_prompt([{"role": "user", "content": "What is the capital of France? Answer in one sentence."}])).ids
model = Qwen3()
c, w, T = model.cfg, model.w, len(ids)
NH, NKV, HD, EPS = model.nh, model.nkv, model.hd, model.eps

# Layer 0's q, k, v for the whole prompt, exactly as ref/model.py computes them.
p = "model.layers.0."
h = rms_norm(w["model.embed_tokens.weight"][ids], w[p + "input_layernorm.weight"], EPS)
q = rms_norm(linear(h, w[p + "self_attn.q_proj.weight"]).reshape(T, NH, HD), w[p + "self_attn.q_norm.weight"], EPS)
k = rms_norm(linear(h, w[p + "self_attn.k_proj.weight"]).reshape(T, NKV, HD), w[p + "self_attn.k_norm.weight"], EPS)
v = linear(h, w[p + "self_attn.v_proj.weight"]).reshape(T, NKV, HD)
cos, sin = rope_tables(HD, c["rope_theta"], np.arange(T))
q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

t = 8
print(f"STEP 1: what token {t} ({tok.decode([ids[t]])!r}) sees in layer 0, query head 0 (KV head 0)")
raw = k[:, 0] @ q[t, 0]                                 # q·k against every position
scaled = raw / np.sqrt(np.float32(HD))
masked = np.where(np.arange(T) > t, -np.inf, scaled)    # causal mask: no looking ahead
weights = softmax(masked)
print(f"  {'pos':>3}  {'token':14} {'q·k':>8}  {'/ sqrt(128)':>11}  {'weight':>7}")
for s in range(t + 3):
    print(f"  {s:>3}  {tok.decode([ids[s]], skip_special_tokens=False)!r:14} {raw[s]:8.2f}  "
          f"{masked[s]:11.3f}  {weights[s]:7.3f}" + ("   (future: masked)" if s > t else ""))
print(f"  the weights add up to {weights.sum():.6f}")

print("\nSTEP 2: grouped-query attention: np.repeat(k, 2, axis=1) lines KV heads up with query heads")
order = np.repeat(np.arange(NKV), NH // NKV)
print("  query head: " + " ".join(f"{i:>2}" for i in range(NH)))
print("  KV head:    " + " ".join(f"{j:>2}" for j in order))

print("\nSTEP 3: the KV cache: feed the prompt one token at a time")
cache, rows = KVCache(1), []
for s in range(T):
    k_all, v_all = cache.append(0, k[s:s + 1], v[s:s + 1])
    rows.append(attention(q[s:s + 1], k_all, v_all))
    if s in (0, 1, 2, T - 1):
        print(f"  after token {s:>2}: cache k {k_all.shape}, v {v_all.shape}; query compared with {k_all.shape[0]} keys")
one_by_one, at_once = np.concatenate(rows), attention(q, k, v)
print(f"  largest difference from doing all {T} at once: {np.abs(one_by_one - at_once).max():.1e}")

print("\nSTEP 4: a 16-bit cache (KVCache(..., round16=True)) rounds k and v to float16")
c16 = KVCache(1, round16=True)
k16, v16 = c16.append(0, k, v)
tiny = float(np.finfo(np.float16).tiny)                 # below this, float16 has fewer digits
normal = np.abs(k) >= tiny
rel = np.abs(k16 - k)[normal] / np.abs(k)[normal]
print(f"  largest |k| here {np.abs(k).max():.1f} and |v| {np.abs(v).max():.2f}; float16 reaches {float(np.finfo(np.float16).max):,.0f}")
print(f"  rounding error of k: at most {rel.max():.1e} of each value, {rel.mean():.1e} on average")
print(f"  ({(~normal).sum()} of {k.size} values are smaller than {tiny:.1e} and lose relative precision,"
      f" but they are too small to matter)")
a16 = attention(q, k16, v16)
print(f"  attention output changes by at most {np.abs(a16 - at_once).max() / np.abs(at_once).max():.1e} (relative to its largest value)")

print("\nSTEP 5: how big the cache gets (float32 / float16)")
per_pos = c["num_hidden_layers"] * 2 * NKV * HD          # layers × (k, v) × 1,024 numbers
print(f"  per position: {c['num_hidden_layers']} layers x 2 x {NKV * HD} = {per_pos:,} numbers"
      f" = {per_pos * 4:,} / {per_pos * 2:,} bytes")
for n in [T, 2000, 2048, c["max_position_embeddings"]]:
    print(f"  {n:>6,} positions: {per_pos * 4 * n / 1e6:9,.1f} MB / {per_pos * 2 * n / 1e6:9,.1f} MB")

print("\nSTEP 6: the whole model, generating with and without the cache")
t0 = time.time()
out, work, cache = [], 0, model.new_cache()
logits = model.forward(ids, cache)
work += T
while (nxt := int(np.argmax(logits[-1]))) not in (151645, 151643):
    out.append(nxt)
    logits = model.forward([nxt], cache)
    work += 1
t_cache = time.time() - t0
print(f"  with the cache:    {tok.decode(out)!r}  {work} token positions through the model, {t_cache:.2f} s")

t0 = time.time()
out2, work = [], 0
while True:
    seq = ids + out2
    logits = model.forward(seq, model.new_cache())       # start from nothing every time
    work += len(seq)
    nxt = int(np.argmax(logits[-1]))
    if nxt in (151645, 151643):
        break
    out2.append(nxt)
t_none = time.time() - t0
print(f"  without the cache: {tok.decode(out2)!r}  {work} token positions through the model, {t_none:.2f} s")

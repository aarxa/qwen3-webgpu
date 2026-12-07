#!/usr/bin/env python3
"""Per-head norm and RoPE on real numbers: layer 0 of the chat prompt from lesson 2.

Run from the project folder:
    python3 lessons/05-rope/trace.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ref.layers import apply_rope, linear, rms_norm, rope_tables  # noqa: E402
from ref.tokenizer import chat_prompt, load_tokenizer  # noqa: E402
from ref.weights import load_safetensors  # noqa: E402

MODEL = ROOT / "models" / "Qwen3-0.6B"
cfg = json.loads((MODEL / "config.json").read_text())
HD, THETA, EPS = cfg["head_dim"], cfg["rope_theta"], cfg["rms_norm_eps"]
NH, NKV = cfg["num_attention_heads"], cfg["num_key_value_heads"]

print(f"STEP 1: one frequency per pair, theta = {THETA:,}")
cos1, sin1 = rope_tables(HD, THETA, [1])     # position 1: the angle is the frequency itself
freq = np.arctan2(sin1[0], cos1[0])
print(f"  {'pair':>4}  {'radians per position':>20}  {'one full turn every':>22}")
for i in [0, 1, 8, 16, 32, 48, 63]:
    f = float(1.0 / THETA ** (2 * i / HD))
    print(f"  {i:>4}  {f:>20.3g}  {2 * np.pi / f:>16,.1f} positions")
print(f"  (pair 0 from the table at position 1: angle {freq[0]:.4f} rad)")

print("\nSTEP 2: layer 0's q and k for the chat prompt")
tok = load_tokenizer()
ids = tok.encode(chat_prompt([{"role": "user", "content": "What is the capital of France? Answer in one sentence."}])).ids
w = load_safetensors(MODEL / "model.safetensors")
p = "model.layers.0."
T = len(ids)
h = rms_norm(w["model.embed_tokens.weight"][ids], w[p + "input_layernorm.weight"], EPS)
q = linear(h, w[p + "self_attn.q_proj.weight"]).reshape(T, NH, HD)
k = linear(h, w[p + "self_attn.k_proj.weight"]).reshape(T, NKV, HD)
print(f"  {T} tokens; q {q.shape}, k {k.shape}")

print("\nSTEP 3: RMSNorm on each head (q_norm, k_norm), for token 8 ' France'")
qn = rms_norm(q, w[p + "self_attn.q_norm.weight"], EPS)
kn = rms_norm(k, w[p + "self_attn.k_norm.weight"], EPS)
rms = lambda a: np.sqrt(np.mean(a * a, axis=-1))  # noqa: E731
print(f"  q heads, RMS before: {rms(q[8]).min():.2f} to {rms(q[8]).max():.2f}   after: {rms(qn[8]).min():.2f} to {rms(qn[8]).max():.2f}")
print(f"  k heads, RMS before: {rms(k[8]).min():.2f} to {rms(k[8]).max():.2f}   after: {rms(kn[8]).min():.2f} to {rms(kn[8]).max():.2f}")
kw = w[p + "self_attn.k_norm.weight"]
print(f"  the k_norm weight sets the scale: its largest entry is {kw.max():.1f}, its mean {kw.mean():.2f}")

print("\nSTEP 4: rotate. Pair 0 of q head 0 for ' France' (position 8) is elements 0 and 64")
cos, sin = rope_tables(HD, THETA, np.arange(T))
qr = apply_rope(qn, cos, sin)
a, b = qn[8, 0, 0], qn[8, 0, 64]
c, s = cos[8, 0], sin[8, 0]
print(f"  (a, b) = ({a:.4f}, {b:.4f}), angle = 8 x 1 rad, cos = {c:.4f}, sin = {s:.4f}")
print(f"  a·cos − b·sin = {a * c - b * s:.4f}    b·cos + a·sin = {b * c + a * s:.4f}")
print(f"  apply_rope gives            ({qr[8, 0, 0]:.4f}, {qr[8, 0, 64]:.4f})")
print(f"  length of the head before {np.linalg.norm(qn[8, 0]):.4f}, after {np.linalg.norm(qr[8, 0]):.4f}")
print(f"  position 0 (angle 0) is left unchanged: {np.array_equal(qr[0], qn[0])}")

print("\nSTEP 5: the score q·k depends only on the distance between positions")
qv, kv = qn[8:9, 0:1], kn[3:4, 0:1]    # q of ' France' (head 0), k of 'What' (KV head 0)


def score(pq, pk):
    cq, sq = rope_tables(HD, THETA, [pq])
    ck, sk = rope_tables(HD, THETA, [pk])
    return float(np.sum(apply_rope(qv, cq, sq) * apply_rope(kv, ck, sk)))


print(f"  without RoPE: {float(np.sum(qv * kv)):.4f}")
for pq, pk in [(8, 3), (108, 103), (1008, 1003), (8, 7), (8, 0)]:
    print(f"  q at {pq:>4}, k at {pk:>4} (distance {pq - pk}): {score(pq, pk):.4f}")

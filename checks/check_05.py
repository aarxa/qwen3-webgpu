#!/usr/bin/env python3
"""Lesson 05: per-head norm and RoPE."""
import numpy as np
from _common import check, close, config, finish, golden, need_golden, weights

from ref.layers import apply_rope, rms_norm, rope_tables

need_golden()
print("Lesson 05: RoPE\n")
g, w, c = golden("chat_long"), weights(), config()
p = "model.layers.0.self_attn."
T, hd = len(g["prompt_ids"]), c["head_dim"]
cos, sin = rope_tables(hd, c["rope_theta"], np.arange(T))

for name, heads in [("q", c["num_attention_heads"]), ("k", c["num_key_value_heads"])]:
    def per_head(name=name, heads=heads):
        x = g["a"][f"{name}_proj"].reshape(T, heads, hd)
        return close(rms_norm(x, w[p + f"{name}_norm.weight"], c["rms_norm_eps"]), g["a"][f"{name}_norm"], what=name)
    check(f"{name}: per-head norm matches", per_head)

    def rope(name=name):
        return close(apply_rope(g["a"][f"{name}_norm"], cos, sin), g["a"][f"{name}_rope"], what=name)
    check(f"{name}: rotation matches over all {T} positions", rope)

def keeps_length():
    x = np.random.default_rng(1).standard_normal((T, 4, hd)).astype(np.float32)
    y = apply_rope(x, cos, sin)
    assert np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1), rtol=1e-5)
    return "rotations don't change a vector's length"
check("rotating keeps every head's length", keeps_length)

def relative():
    rng = np.random.default_rng(2)
    q, k = rng.standard_normal((1, 1, hd)).astype(np.float32), rng.standard_normal((1, 1, hd)).astype(np.float32)
    def dot(pq, pk):
        cq, sq = rope_tables(hd, c["rope_theta"], [pq]); ck, sk = rope_tables(hd, c["rope_theta"], [pk])
        return float(np.sum(apply_rope(q, cq, sq) * apply_rope(k, ck, sk)))
    a, b = dot(10, 3), dot(107, 100)
    assert abs(a - b) < 1e-3 * max(1, abs(a)), f"{a} vs {b}"
    return "q·k depends only on the distance between positions"
check("attention scores depend on distance, not absolute position", relative)
finish("05")

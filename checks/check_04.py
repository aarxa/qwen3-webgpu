#!/usr/bin/env python3
"""Lesson 04: linear layers and the shapes of attention."""
from _common import check, close, config, finish, golden, need_golden, weights

from ref.layers import linear

need_golden()
print("Lesson 04: linear layers\n")
g, w, c = golden("chat_long"), weights(), config()
p = "model.layers.0.self_attn."
for name, key, width in [("q", "q_proj", c["num_attention_heads"] * c["head_dim"]),
                         ("k", "k_proj", c["num_key_value_heads"] * c["head_dim"]),
                         ("v", "v", c["num_key_value_heads"] * c["head_dim"])]:
    def proj(name=name, key=key, width=width):
        got = linear(g["a"]["norm1"], w[p + f"{name}_proj.weight"])
        assert got.shape[1] == width, f"{name}: width {got.shape[1]}, expected {width}"
        return close(got, g["a"][key], what=name) + f", {width} wide"
    check(f"{name} projection matches Hugging Face", proj)
finish("04")

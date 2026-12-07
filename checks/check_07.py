#!/usr/bin/env python3
"""Lesson 07: the MLP."""
from _common import check, close, finish, golden, need_golden, weights

from ref.layers import mlp

need_golden()
print("Lesson 07: the MLP\n")
g, w = golden("chat_long"), weights()
p = "model.layers.0.mlp."

def block():
    got = mlp(g["a"]["norm2"], w[p + "gate_proj.weight"], w[p + "up_proj.weight"], w[p + "down_proj.weight"])
    return close(got, g["a"]["mlp"])
check("layer 0's MLP matches Hugging Face", block)
finish("07")

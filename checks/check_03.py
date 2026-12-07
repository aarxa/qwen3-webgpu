#!/usr/bin/env python3
"""Lesson 03: RMSNorm."""
import numpy as np
from _common import check, close, config, finish, golden, need_golden, weights

from ref.layers import rms_norm

need_golden()
print("Lesson 03: RMSNorm\n")
g = golden("chat_long")

def norm1():
    w = weights()["model.layers.0.input_layernorm.weight"]
    return close(rms_norm(g["a"]["embed"], w, config()["rms_norm_eps"]), g["a"]["norm1"])
check("layer 0's first norm matches Hugging Face", norm1)

def unit_rms():
    x = np.random.default_rng(0).standard_normal((3, 1024)).astype(np.float32) * 7
    y = rms_norm(x, np.ones(1024, np.float32), 1e-6)
    rms = np.sqrt(np.mean(y * y, axis=-1))
    assert np.allclose(rms, 1, atol=1e-5), f"rms after normalizing: {rms}"
    return "every row has RMS 1"
check("with weight = 1, each row comes out with RMS 1", unit_rms)
finish("03")

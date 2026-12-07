"""Smaller weights (Phase 3): 8 or 4 bits per weight instead of 16.

Each row of a weight matrix is cut into groups of 32 numbers. Every group gets one float16 scale,
and each weight becomes a small whole number q:

    weight ≈ q · scale        q in -128..127 (8-bit) or -8..7 (4-bit)

The scale is chosen per group. The simple choice puts the group's largest-magnitude weight exactly
on the end of the range; we also try 16 nearby scales and keep whichever rounds the group with the
least total error, which matters a lot at 4 bits.

Measured on the answer-key prompts (tools/quant_eval.py): 8-bit gives nearly the same answers as
16-bit; 4-bit is clearly worse on a model this small.
"""

import numpy as np

GROUP = 32
SEARCH = np.linspace(0.75, 1.15, 17)

MATRIX_SUFFIXES = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                   "gate_proj.weight", "up_proj.weight", "down_proj.weight")


def quantize(w, bits, group=GROUP, search=True):
    """w: [N, K] float32. Returns (q int8 [N, K], scale float16 [N, K // group])."""
    N, K = w.shape
    g = w.reshape(N, K // group, group)
    qmax = 2 ** (bits - 1)
    idx = np.argmax(np.abs(g), axis=-1)
    extreme = np.take_along_axis(g, idx[..., None], axis=-1)[..., 0]
    base = extreme / -qmax   # the largest-magnitude weight lands exactly on -qmax
    best_q = best_s = best_err = None
    for f in (SEARCH if search else [1.0]):
        s16 = (base * f).astype(np.float16)
        s = s16.astype(np.float32)[..., None]
        safe = np.where(s == 0, 1.0, s)
        q = np.clip(np.round(g / safe), -qmax, qmax - 1)
        err = np.sum((q * s - g) ** 2, axis=-1)
        if best_err is None:
            best_q, best_s, best_err = q, s16, err
        else:
            better = err < best_err
            best_q = np.where(better[..., None], q, best_q)
            best_s = np.where(better, s16, best_s)
            best_err = np.minimum(err, best_err)
    return best_q.reshape(N, K).astype(np.int8), best_s


def dequantize(q, scale, group=GROUP):
    N, K = q.shape
    out = q.reshape(N, K // group, group).astype(np.float32) * scale.astype(np.float32)[..., None]
    return out.reshape(N, K)


def pack(q, bits):
    """Bytes as the GPU reads them: 8-bit = one byte per weight; 4-bit = 8 weights per u32,
    stored as q + 8 (0..15), weight k in bits 4·(k mod 8) and up."""
    if bits == 8:
        return q.astype(np.int8).tobytes()
    N, K = q.shape
    nib = (q.astype(np.int16) + 8).astype(np.uint32).reshape(N, K // 8, 8)
    words = np.zeros((N, K // 8), dtype=np.uint32)
    for i in range(8):
        words |= nib[..., i] << np.uint32(4 * i)
    return words.astype("<u4").tobytes()


# The two formats the engine ships, besides the original 16-bit weights.
FORMATS = {
    "q8": {"layer_bits": 8, "embed_bits": 8},
    # 4-bit layers, but the output table (also the embedding table) stays at 8 bits: it turns the
    # final vector into scores directly, and at 4 bits it costs noticeably more quality.
    "q4": {"layer_bits": 4, "embed_bits": 8},
}


def quantized_weights(weights, fmt):
    """The 16-bit weights with every big matrix replaced by its rounded version (for the NumPy model)."""
    spec = FORMATS[fmt]
    out = dict(weights)
    for name, t in weights.items():
        if name.endswith(MATRIX_SUFFIXES):
            out[name] = dequantize(*quantize(t, spec["layer_bits"]))
        elif name in ("model.embed_tokens.weight", "lm_head.weight"):
            out[name] = dequantize(*quantize(t, spec["embed_bits"]))
    return out

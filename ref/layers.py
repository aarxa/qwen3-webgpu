"""The building blocks of a Qwen3 layer, in plain NumPy (lessons 03 to 07).

Shapes use these letters:
  T  = number of tokens being processed now
  S  = number of tokens in the KV cache (all positions so far)
  H  = hidden size (1,024 for Qwen3-0.6B)
  nh = query heads (16), nkv = key/value heads (8), hd = head size (128)
"""

import numpy as np


# ---------- Lesson 03: RMSNorm ----------

def rms_norm(x, weight, eps):
    """Scale each vector so its root-mean-square is 1, then multiply by a learned weight.

    x: [..., d], weight: [d]. Works on the last axis, so the same function normalizes a
    whole hidden vector (d = 1,024) or each attention head separately (d = 128).
    """
    x = x.astype(np.float32)
    mean_square = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(mean_square + eps) * weight


# ---------- Lesson 04: linear layers ----------

def linear(x, w):
    """y = x · Wᵀ. Weights are stored PyTorch-style as [out, in], one row per output."""
    return x @ w.T


# ---------- Lesson 05: RoPE ----------

def rope_tables(head_dim, theta, positions):
    """cos and sin of every (position, frequency) pair: two arrays of shape [T, hd/2].

    Frequency i turns by theta^(-2i/hd) radians per position: the first pairs spin fast,
    the last ones very slowly. Computed in float32 to match the reference implementation.
    """
    exponents = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    inv_freq = np.float32(1.0) / (np.float32(theta) ** exponents)          # [hd/2]
    angles = np.asarray(positions, dtype=np.float32)[:, None] * inv_freq   # [T, hd/2]
    return np.cos(angles), np.sin(angles)


def apply_rope(x, cos, sin):
    """Rotate pairs of numbers in each head by an angle that depends on the token's position.

    x: [T, heads, hd]. Qwen pairs element i with element i + hd/2 (the "rotate half" layout),
    and turns each pair (a, b) into (a·cos − b·sin, b·cos + a·sin).
    """
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]   # same angle for every head
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


# ---------- Lesson 06: attention with a KV cache ----------

class KVCache:
    """Keeps every layer's keys and values for all tokens seen so far.

    Without it, generating token 500 would mean recomputing keys and values for the 499
    tokens before it, in every layer. With it, each new token only adds its own.
    """

    def __init__(self, n_layers, round16=False):
        self.k = [None] * n_layers   # each: [S, nkv, hd]
        self.v = [None] * n_layers
        self.length = 0              # how many positions are filled
        self.round16 = round16       # store keys/values rounded to float16, like the GPU's 16-bit cache

    def append(self, layer, k_new, v_new):
        if self.round16:
            k_new = k_new.astype(np.float16).astype(np.float32)
            v_new = v_new.astype(np.float16).astype(np.float32)
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k_new, v_new
        else:
            self.k[layer] = np.concatenate([self.k[layer], k_new])
            self.v[layer] = np.concatenate([self.v[layer], v_new])
        return self.k[layer], self.v[layer]


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)   # subtract the max so exp() can't overflow
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def attention(q, k, v):
    """Causal grouped-query attention.

    q: [T, nh, hd] for the T newest tokens; k, v: [S, nkv, hd] for every position so far
    (the newest T included). Returns [T, nh * hd].
    """
    T, nh, hd = q.shape
    S, nkv, _ = k.shape
    group = nh // nkv
    # Grouped-query attention: query heads 0 and 1 share key/value head 0, heads 2 and 3
    # share head 1, and so on. Repeating k and v makes them line up with the query heads.
    k = np.repeat(k, group, axis=1)   # [S, nh, hd]
    v = np.repeat(v, group, axis=1)

    scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(np.float32(hd))   # [nh, T, S]
    # Causal mask: new token t sits at position S - T + t and may only look at
    # positions up to and including its own.
    query_pos = S - T + np.arange(T)
    future = np.arange(S)[None, :] > query_pos[:, None]                 # [T, S]
    scores = np.where(future[None, :, :], -np.inf, scores)

    weights = softmax(scores, axis=-1)                                  # [nh, T, S]
    out = np.einsum("hts,shd->thd", weights, v)                         # [T, nh, hd]
    return out.reshape(T, nh * hd).astype(np.float32)


# ---------- Lesson 07: the MLP ----------

def silu(x):
    """x · sigmoid(x): like ReLU, but smooth and slightly negative just below zero."""
    with np.errstate(over="ignore"):
        return x / (np.float32(1.0) + np.exp(-x))


def mlp(x, gate_w, up_w, down_w):
    """SwiGLU: two projections up to 3,072, one gates the other, then one projection back down."""
    return linear(silu(linear(x, gate_w)) * linear(x, up_w), down_w)

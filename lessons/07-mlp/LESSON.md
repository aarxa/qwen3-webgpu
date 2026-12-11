# Lesson 7: The MLP: SwiGLU

## 1. The shape

The second half of every layer is the **MLP** (multi-layer perceptron, here also called the feed-forward
block). It has three matrices: `gate_proj` and `up_proj` are [3072, 1024], `down_proj` is [1024, 3072].
3,072 is `intermediate_size` in `config.json`, three times the hidden size.

```
            ┌─ gate_proj ─► g [3072] ─► SiLU ─┐
h [1024] ───┤                                 ×  (element by element) ─► [3072] ─► down_proj ─► [1024]
            └─ up_proj ───► u [3072] ─────────┘
```

All of it is one line (`mlp`, `ref/layers.py:126-128`):

```python
return linear(silu(linear(x, gate_w)) * linear(x, up_w), down_w)
```

In `forward`, the input is the residual stream after `post_attention_layernorm`, and the output is added
back to the stream (`ref/model.py:68-70`).

The MLP works on each token by itself: row t of the output depends only on row t of the input. Attention
moves information between tokens; the MLP transforms each token's vector on its own. That is also why the
MLP needs no cache.

## 2. SiLU

**SiLU** (sigmoid linear unit, also called Swish) is `silu(x) = x · sigmoid(x) = x / (1 + e^(−x))`
(`ref/layers.py:120`):

| x | −6 | −3 | −1.28 | −1 | 0 | 1 | 3 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| silu(x) | −0.0148 | −0.1423 | −0.2785 | −0.2689 | 0 | 0.7311 | 2.8577 | 5.9852 |
| ReLU(x) | 0 | 0 | 0 | 0 | 0 | 1 | 3 | 6 |

For large x it is almost x, for very negative x almost 0, like ReLU. Unlike ReLU it is smooth and dips
slightly below zero, to a lowest value of −0.2785 at x ≈ −1.278.

One float detail: for x below about −88.7, `exp(−x)` overflows float32 to infinity, and x / ∞ = −0, which
is the right limit. NumPy would print an overflow warning, so `np.errstate(over="ignore")` silences it
(`ref/layers.py:122`).

## 3. The gate

**GLU** (gated linear unit) means one projection, after an activation, decides element by element how
much of another projection passes through. With SiLU as the activation it is called **SwiGLU**. A plain
MLP is `down(act(up(x)))` with two matrices; SwiGLU adds the third matrix, `gate`. In published
experiments it trains better than a plain MLP with the same number of weights, which is why many recent
LLMs, Qwen3 among them, use it.

Real numbers: " France" (token 8 of the chat prompt) in layer 0, after `post_attention_layernorm`:

| i | gate g | silu(g) | up u | silu(g) · u |
| --- | --- | --- | --- | --- |
| 0 | −0.898 | −0.260 | 1.164 | −0.303 |
| 1 | 1.623 | 1.355 | 0.428 | 0.581 |
| 2 | 0.117 | 0.062 | −0.077 | −0.005 |
| 3 | 0.546 | 0.346 | 0.099 | 0.034 |

Over all 3,072 entries for this token, 69.6% of the gate values are negative, so most of SiLU's outputs
are small negative numbers, and 14.7% are within ±0.05 of zero: those entries are almost switched off,
whatever `up` says. `down_proj` then maps the 3,072 products back to 1,024 numbers. Here they have RMS
0.173 (the input had 0.435), and they are added to the residual stream.

## 4. What it costs

| Part of one layer | Numbers |
| --- | --- |
| attention matrices (q, k, v, o) | 6,291,456 |
| MLP matrices (gate, up, down) | 9,437,184 |

The MLP is 60% of each layer's weights, and over 28 layers 264,241,152 numbers, 44% of the whole model.
Each token does one multiply-add per weight, so the MLP is also the largest share of the bytes read per
decoded token.

On the GPU, `gate_proj` and `up_proj` are stacked into one 6,144-row matrix at load time
(`web/engine/weights.js:11`). One kernel computes gate row n and up row n together, with the RMSNorm folded
in, and stores only `silu(g) · u` (`gateUpFused` at `web/engine/kernels.js:175`, and the `gateUp` option
of `matvecSG` at `web/engine/kernels.js:874`). The down projection adds its result straight into the
residual stream. Lesson 12 covers these fusions.

## 5. Read it, then rebuild it

Copy `ref/layers.py` somewhere safe, delete the bodies of `silu` and `mlp`, and write them again from this
page. Check with:

```bash
./run 07
```

The checker runs layer 0's MLP on the 143-token prompt and compares it with Hugging Face.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `silu` is one line. Keep the constant float32 (`np.float32(1.0)`) so the result stays float32.
- `mlp` is one line built from `linear` (lesson 4) and `silu`.
- The gate and up results are multiplied element by element: `*`, not `@`.
- SiLU goes on the gate only, never on up.

</details>

## 6. Check your understanding

Answer these in your own words. Short answers are fine.

1. What are the shapes of the three MLP matrices, and why do gate and up have the same shape?
2. Work out silu(−1) by hand. Why can SiLU output a negative number when ReLU can't?
3. Why does the MLP need no KV cache, while attention does?
4. Interview: what does "gated" mean in SwiGLU? How many weights does it add compared with a plain
   two-matrix MLP of the same width (3,072)?
5. Interview: in one Qwen3-0.6B layer, which reads more weight bytes per token, attention or the MLP, and
   by how much?

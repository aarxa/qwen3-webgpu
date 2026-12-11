# Lesson 6: Attention with a KV cache

## 1. What attention computes

Attention is the only place where tokens exchange information. For each new token and each of the 16
query heads (`attention`, `ref/layers.py:92`):

1. **Score** every visible position j: `s_j = q · k_j / sqrt(128)`.
2. **Mask** the positions after this token (section 2).
3. **Softmax** the scores into weights that are ≥ 0 and add up to 1.
4. **Mix**: the output is `Σ_j weight_j · v_j`, a weighted average of the value vectors.

The 16 head outputs (128 numbers each) are laid side by side, 2,048 numbers, and `o_proj` brings them back
to 1,024 (lesson 4). A **query** asks "what am I looking for", a **key** says "what I contain", and a
**value** is what gets copied when the key matches.

Why divide by sqrt(128) = 11.31: a dot product of 128-number vectors grows with the square root of the
length. Without the scaling the scores would be larger and the softmax would put nearly all its weight
on one position.

## 2. The causal mask, and softmax

A token may look at itself and at earlier tokens, never later ones. That is how the model was trained to
predict the next token. In code (`ref/layers.py:109-111`), new token t of this step sits at position
`S − T + t`, and every later position gets the score −∞, whose exponential is 0. For a 4-token prompt
(T = S = 4):

```
             key position →  0  1  2  3
query at 0                   ✓  ·  ·  ·
query at 1                   ✓  ✓  ·  ·
query at 2                   ✓  ✓  ✓  ·
query at 3                   ✓  ✓  ✓  ✓
```

When decoding one token (T = 1), the new token sits at the last position, so nothing is masked.

Softmax is `exp(s_j − max) / Σ exp(s_k − max)` (`ref/layers.py:86`). Subtracting the max does not change
the result (it cancels), but it keeps every `exp` at or below 1, so nothing overflows: float32 `exp`
overflows above about 88.7.

Real numbers: " France" (position 8) in layer 0, query head 0. `trace.py` prints this table.

| Pos | Token | q · k | / 11.31 | Weight |
| --- | --- | --- | --- | --- |
| 0 | `<\|im_start\|>` | 51.03 | 4.510 | 0.033 |
| 1 | `user` | 27.56 | 2.436 | 0.004 |
| 2 | `\n` | 60.74 | 5.369 | 0.078 |
| 3 | `What` | 71.73 | 6.340 | 0.207 |
| 4 | ` is` | 73.76 | 6.519 | 0.248 |
| 5 | ` the` | 66.54 | 5.882 | 0.131 |
| 6 | ` capital` | 50.61 | 4.473 | 0.032 |
| 7 | ` of` | 73.89 | 6.531 | 0.251 |
| 8 | ` France` | 41.64 | 3.681 | 0.015 |
| 9 | `?` | 66.00 | −∞ (masked) | 0 |

## 3. Grouped-query attention by repeating

q has 16 heads, k and v have 8 (lesson 4). `np.repeat(k, 2, axis=1)` turns [S, 8, 128] into [S, 16, 128]
as kv 0, kv 0, kv 1, kv 1, …, so query heads 0 and 1 meet KV head 0 (`ref/layers.py:103-104`). It must
be `repeat`, not `tile`: `tile` would give kv 0 … kv 7, kv 0 … kv 7 and pair query head 1 with KV head 1.

Two `einsum` calls do the rest: `"thd,shd->hts"` makes every score at once, [16, T, S], and
`"hts,shd->thd"` mixes the values (`ref/layers.py:106` and `:114`). Repeating copies k and v. The GPU
skips the copy: each workgroup of `attnPartial` (`web/engine/kernels.js:911`) loads one KV head and uses
it for both query heads of its group (lesson 12).

## 4. The KV cache

Generation is a loop that adds one token per step. A token's keys and values never change once computed:
the mask means earlier tokens never see later ones, so nothing that happens later can change them. So
compute them once and keep them. That store is the **KV cache** (`KVCache`, `ref/layers.py:61`): for each
of the 28 layers, a k array and a v array of shape [S, 8, 128]. Each step `append`s its T new rows
(`ref/layers.py:74`) and attends over all S rows. Queries are not cached: an old query is never used again.

Cost of generating the token at position n:

| | Weight matrices process | Attention compares | Per token |
| --- | --- | --- | --- |
| no cache | all n tokens again | n queries × n keys | O(n²) |
| with the cache | 1 token | 1 query × n keys | O(n) |

Concretely, "The capital of France is Paris." after the 24-token prompt takes 8 model calls (7 tokens and
the stop token). With the cache they push 24 + 7 = 31 token positions through the model; without it,
24 + 25 + … + 31 = 220. The trace runs both and times them. In NumPy the time gap is smaller than the work
gap, because a call with many tokens reads each weight once for all of them; the gap grows with every token.
On the GPU, the engine without a cache is 28× slower (11.5 vs 318 tokens/s at 8 bits, RESULTS.md).

Two details in the code:

- `cache.length` counts filled positions, but `append` does not change it. `forward` adds T once, after all
  28 layers have appended the same positions (`ref/model.py:77`).
- `np.concatenate` copies the whole cache on every append, so appending gets slower as S grows. That is
  fine for a reference. The GPU engine allocates each layer's cache once at full size and writes new rows
  in place (`_kv`, `web/engine/model.js:205`; lesson 10).

## 5. Cache size, and the 16-bit option

Per position the cache holds 28 layers × 2 (k and v) × 1,024 numbers (8 heads × 128) = 57,344 numbers:
229,376 bytes in float32, 114,688 in float16.

| Positions | float32 | float16 |
| --- | --- | --- |
| 2,000 | 459 MB | 229 MB |
| 2,048 (the GPU engine's limit) | 470 MB | 235 MB |
| 40,960 (the model's limit) | 9.4 GB | 4.7 GB |

Every decode step reads the whole cache, so at 2,000 positions attention alone reads 459 MB per token in
float32, more than the 4-bit weights. A 16-bit cache halves that, and the GPU engine now uses one by
default. To give it an answer key, the NumPy cache can round the same way: `KVCache(n_layers, round16=True)`
sends k and v through float16 and back before storing them (`ref/layers.py:75-77`), and
`Qwen3(kv16=True)` turns it on for the whole model (`ref/model.py:22`, `:34`).

Why float16 is safe for keys and values here:

- **Range.** Keys come out of `k_norm`, whose fixed weight sets their size; values are a projection of a
  normalized vector. Neither grows with the residual stream. Over all 28 layers and the four test prompts
  the largest |k| is 517.8 and the largest |v| 85.2; float16 goes up to 65,504.
- **Precision.** float16 has 10 mantissa bits (bf16 has 7), so rounding moves each value by at most
  4.9e-4 of itself (1.8e-4 on average for the keys). Only values below 6.1e-5 lose more, and they are too
  small to matter.
- **Measured.** With 16-bit weights and the rounded cache, every layer's output stays within a relative
  error of 8.1e-4 of the float32-cache run (the checkers allow 1e-3). Greedy decoding picks the same tokens
  on all four test prompts, with 16-, 8- and 4-bit weights (`golden/kv16/`, made by
  `tools/make_kv16_keys.py`).

How the GPU packs two float16 values into each 32-bit word, and reads them back, is in lesson 12.

## 6. Read it, then rebuild it

```bash
python3 lessons/06-attention/trace.py
```

Then copy `ref/layers.py` somewhere safe, delete the bodies of `softmax`, `attention` and
`KVCache.append`, and write them again from this page. Check with:

```bash
./run 06
```

The checker runs attention over the whole 143-token prompt against Hugging Face, then feeds the same prompt
one token at a time through a `KVCache` and expects the same answer, and checks that the first token
(which can only see itself) outputs its own v.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `query_pos = S - T + np.arange(T)`; the mask is `np.arange(S)[None, :] > query_pos[:, None]`, shape [T, S].
- `np.where(mask[None], -np.inf, scores)` applies the same mask to all 16 heads.
- At the end, [T, 16, 128] → `reshape(T, 2048)`: heads side by side, in the same order as q_proj's outputs.
- In `append`, the first call has nothing to concatenate with; keep `round16` before storing.

</details>

## 7. Check your understanding

Answer these in your own words. Short answers are fine.

1. Why can keys and values be cached, but queries don't need to be?
2. In a decode step (T = 1), what does the causal mask remove?
3. What would `np.tile(k, (1, 2, 1))` pair query head 1 with, and why is that wrong?
4. Interview: Qwen3-0.6B has 8 KV heads instead of 16. How many bytes of cache does that save per
   position in float32, and at the engine's 2,048-position limit?
5. Interview: why does a KV cache turn O(n²) work per token into O(n), what does it cost in exchange, and
   why is float16 good enough for it in this model?

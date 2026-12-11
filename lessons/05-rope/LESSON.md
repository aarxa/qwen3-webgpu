# Lesson 5: RoPE: how the model knows word order

## 1. The problem

Attention (lesson 6) compares the newest token's query with every key by a dot product. Nothing in a dot
product knows where the two tokens sit. Without help, "dog bites man" and "man bites dog" would look the
same to it: the same set of vectors.

**RoPE** (rotary position embedding) fixes this by turning q and k by an angle that depends on the token's
position, just before attention. Nothing is added to the hidden state, and v is left alone: only the
scores, which decide who looks at whom, need to know about position.

## 2. Rotating a pair of numbers

Treat two numbers (a, b) as a point in the plane. Turning it by an angle θ gives

```
a' = a·cos θ − b·sin θ
b' = b·cos θ + a·sin θ
```

A rotation never changes a vector's length. RoPE cuts each 128-number head into 64 pairs and turns pair
i by `position × f_i`, where `f_i` is that pair's frequency (section 3).

Here is why that encodes order. Turn q (at position m) by m·f and k (at position n) by n·f. Their dot
product only depends on the difference of the two angles, (m − n)·f. So the score sees **how far apart**
the tokens are, not where they are. Real numbers from layer 0, head 0, with q from " France" and k from
"What" (`trace.py` prints them):

| q at | k at | Distance | q · k |
| --- | --- | --- | --- |
| (no RoPE) | | | 82.54 |
| 8 | 3 | 5 | 71.73 |
| 108 | 103 | 5 | 71.73 |
| 1,008 | 1,003 | 5 | 71.73 |
| 8 | 7 | 1 | 84.80 |
| 8 | 0 | 8 | 72.22 |

## 3. Frequencies, with theta = 1,000,000

Pair i (i = 0 … 63) turns by `f_i = theta^(−2i/128)` radians per position. Qwen3 sets
`"rope_theta": 1000000` in `config.json`.

| Pair i | Radians per position | One full turn every |
| --- | --- | --- |
| 0 | 1 | 6.3 positions |
| 8 | 0.178 | 35.3 positions |
| 16 | 0.0316 | 199 positions |
| 32 | 0.001 | 6,283 positions |
| 48 | 3.16e-5 | 198,692 positions |
| 63 | 1.24e-6 | 5.06 million positions |

Fast pairs tell neighbors apart; slow pairs barely move across the whole context, so they still carry
information over long distances. A bigger theta stretches the slow end. With theta = 10,000 (the value in
the original RoPE paper) the slowest pair turns once every 54,410 positions, close to Qwen3's 40,960-token
limit (`max_position_embeddings`). With 1,000,000, 23 of the 64 pairs never complete a turn within 40,960
positions, so no two positions in the context look alike to them.

`rope_tables` (`ref/layers.py:35`) builds the cos and sin of every (position, pair) angle for the positions
in this step: two arrays of shape [T, 64]. The positions start where the cache left off,
`cache.length + arange(T)` (`ref/model.py:45`), so during decoding the new token's position is the number
of tokens already in the cache. The tables are made once per call and shared by all 28 layers
(`ref/model.py:46`).

The docstring says they are computed in float32 to match Hugging Face. That is measurable: on the
143-token prompt, float32 tables match its rotated q to a relative error of 9.5e-8, float64 tables to
1.7e-6. Both pass, but float32 is the closer match.

## 4. "Rotate half": which numbers are paired

There are two common layouts, and they are not interchangeable:

```
interleaved (original paper, GPT-J):     pairs (0,1) (2,3) (4,5) … (126,127)
rotate half (GPT-NeoX, Qwen):            pairs (0,64) (1,65) (2,66) … (63,127)
```

Qwen pairs element i with element i + 64. `apply_rope` (`ref/layers.py:47`) splits each head into a first
half `a` and a second half `b`, and returns `concat(a·cos − b·sin, b·cos + a·sin)`. The math is equally
good either way, but the weights were trained with one layout. Using the interleaved layout on Qwen's q
gives a relative error of 1.6 against Hugging Face: garbage.

Worked example, " France" at position 8, query head 0, pair 0 (elements 0 and 64):

```
(a, b) = (0.4233, −2.0984)        angle = 8 × 1 rad      cos = −0.1455   sin = 0.9894
a' = 0.4233·(−0.1455) − (−2.0984)·0.9894 = 2.0145
b' = (−2.0984)·(−0.1455) + 0.4233·0.9894 = 0.7241
```

The whole head's length is 17.3927 before and after. At position 0 every angle is 0, so the first token's
q and k are not changed at all.

## 5. Qwen3's per-head norm: q_norm and k_norm

Before RoPE, Qwen3 runs RMSNorm (lesson 3) on **each head** of q and k separately, with a learned
128-number weight that all heads share: `self_attn.q_norm.weight` and `self_attn.k_norm.weight`. This is
often called **QK-norm** (`ref/model.py:59-60`; the same `rms_norm`, now over the last axis of 128).

Why: a score q·k grows with the sizes of q and k. If some heads produce huge vectors, the softmax in
attention turns into a hard pick of one position, and training becomes unstable. Normalizing each head
pins its size to what the learned weight says. For " France" in layer 0:

| | RMS per head before | RMS per head after |
| --- | --- | --- |
| 16 query heads | 0.18 to 0.48 | 1.36 to 3.07 |
| 8 key heads | 0.20 to 0.51 | 4.24 to 38.73 |

The weight, not the input, now sets the scale: layer 0's `k_norm.weight` has a largest entry of 96.5.

The order in `forward` is: project, reshape into heads, norm, RoPE, then into the cache
(`ref/model.py:56-63`). Because a rotation keeps lengths, doing the norm before RoPE means the cached keys
have exactly the size the norm gave them.

On the GPU, one kernel does the per-head norm, the rotation and the cache write for all heads in one
dispatch: `qkNormRopeStore` in `web/engine/kernels.js:332` (lesson 12). The cos and sin tables are filled
once for every position on the CPU (`_writeRopeTables`, `web/engine/model.js:219`).

## 6. Read it, then rebuild it

Run the trace first. It builds layer 0's q and k for the chat prompt from scratch and prints every number
in this lesson:

```bash
python3 lessons/05-rope/trace.py
```

Then copy `ref/layers.py` somewhere safe, delete the bodies of `rope_tables` and `apply_rope`, and write
them again from this page. Check with:

```bash
./run 05
```

The checker compares the per-head norm and the rotation of q and k with Hugging Face over all 143
positions of the long prompt, checks that rotating keeps every head's length, and checks that q·k at
positions (10, 3) equals q·k at (107, 100).

<details>
<summary>Hints (open only if you're stuck)</summary>

- `np.arange(0, 128, 2, dtype=np.float32) / 128` gives the 64 exponents 0, 2/128, …, 126/128.
- `positions[:, None] * inv_freq[None, :]` is an outer product: shape [T, 64].
- In `apply_rope`, x is [T, heads, 128] but the tables are [T, 64]. `cos[:, None, :]` adds a heads axis so
  one table serves every head.
- The second half uses a plus sign: `b·cos + a·sin`.
- Keep everything float32.

</details>

## 7. Check your understanding

Answer these in your own words. Short answers are fine.

1. Why does a rotation leave the length of each head unchanged? Why does that make the order "norm, then
   RoPE" safe?
2. With 30 tokens already in the cache, what position does the next token get, and which line sets it?
3. If you paired elements (0,1), (2,3), … instead of (0,64), (1,65), …, would the model still work? Why?
4. Interview: why does RoPE rotate q and k but not v?
5. Interview: why do long-context models use a large theta such as 1,000,000? What happens to the slowest
   pairs when theta grows?

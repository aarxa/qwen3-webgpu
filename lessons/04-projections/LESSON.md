# Lesson 4: Linear layers and the shapes of grouped-query attention

## 1. A linear layer

A **linear layer** (also called a **projection**) multiplies a vector by a matrix. Each output is the dot
product of one row of the matrix with the input:

```
y[j] = W[j, 0]·x[0] + W[j, 1]·x[1] + … + W[j, 1023]·x[1023]
```

Qwen3's linear layers have no bias term (`"attention_bias": false` in `config.json`), so that is all
there is. The weights are stored PyTorch-style as **[out, in]**: one row per output. For a batch of T
tokens, `x` is [T, in], and the whole layer is one line (`ref/layers.py:30`):

```python
return x @ w.T          # [T, in] @ [in, out] -> [T, out]
```

`w.T` costs nothing in NumPy: it is a view of the same memory, read in a different order.

Worked example: " France" (token 8 of the chat prompt) after layer 0's first RMSNorm is a vector of
1,024 numbers. `model.layers.0.self_attn.q_proj.weight` is [2048, 1024]. The first output is the dot
product of row 0 with that vector: 0.02275. The other 2,047 outputs come from rows 1 to 2,047.

The [out, in] layout is **row-major** by output: row j is 1,024 numbers next to each other in memory, so
computing one output reads one contiguous stretch. The GPU's matrix-vector kernels are built around that
(lesson 11).

## 2. Every matrix in one layer

| Weight | Shape [out, in] | Numbers | Job |
| --- | --- | --- | --- |
| `self_attn.q_proj` | [2048, 1024] | 2,097,152 | queries: 16 heads × 128 |
| `self_attn.k_proj` | [1024, 1024] | 1,048,576 | keys: 8 heads × 128 |
| `self_attn.v_proj` | [1024, 1024] | 1,048,576 | values: 8 heads × 128 |
| `self_attn.o_proj` | [1024, 2048] | 2,097,152 | 16 heads back to the hidden size |
| `mlp.gate_proj`, `mlp.up_proj` | [3072, 1024] each | 3,145,728 each | the MLP (lesson 7) |
| `mlp.down_proj` | [1024, 3072] | 3,145,728 | the MLP |
| 4 norm weights | 1,024, 1,024, 128, 128 | 2,304 | lessons 3 and 5 |
| **One layer** | | **15,730,944** | |

For the whole model: 28 layers × 15,730,944 = 440,466,432, plus the embedding table (155,582,464) and the
final norm (1,024), is 596,049,920 numbers, 1.19 GB in bf16. To generate one token, every matrix is used
once for that token: about 596 million multiply-adds, each with a different weight. That is why decoding
is limited by how fast the weights can be read (lesson 11).

One oddity: `q_proj` has 2,048 outputs, twice the hidden size of 1,024. Many models choose
heads × head size = hidden size. Qwen3-0.6B keeps a head size of 128 anyway, so attention works in a
2,048-wide space and `o_proj` brings it back to 1,024.

## 3. Heads are a reshape

An **attention head** is an independent slice of q, k and v, 128 numbers each, that runs its own
attention (lesson 6). No copying is needed to make heads: the 2,048 outputs of `q_proj` are just 16
heads side by side, and a reshape (`ref/model.py:56-58`) gives them their own axis:

```
q   [T, 2048]  →  [T, 16, 128]     [ head 0 | head 1 | … | head 15 ]   each 128 wide
k   [T, 1024]  →  [T,  8, 128]     [ kv 0 | kv 1 | … | kv 7 ]
v   [T, 1024]  →  [T,  8, 128]     [ kv 0 | kv 1 | … | kv 7 ]
```

So head 3 of q is outputs 384 to 511, which come from rows 384 to 511 of `q_proj.weight`.

## 4. Grouped-query attention

In ordinary **multi-head attention** (MHA), every query head has its own key head and value head. In
**grouped-query attention** (GQA), several query heads share one key/value (KV) head. Qwen3-0.6B has 16
query heads and 8 KV heads, a group of 2. Query head j uses KV head j // 2:

```
query heads:   0  1 │ 2  3 │ 4  5 │ 6  7 │ 8  9 │ 10 11 │ 12 13 │ 14 15
KV heads:       0   │  1   │  2   │  3   │  4   │   5   │   6   │   7
```

What it saves:

- **Weights.** With MHA, `k_proj` and `v_proj` would each be [2048, 1024]. GQA saves 2,097,152 numbers per
  layer, 58,720,256 over 28 layers, almost 10% of the model.
- **The KV cache**, which matters more. Lesson 6 stores every past token's keys and values; with 8 KV
  heads instead of 16 that store is half the size, and so is the memory attention reads per token.

The cost is some quality: query heads in a pair must agree on what to compare against and what to read.
GQA sits between MHA (one KV head per query head) and multi-query attention (one KV head for all).

## 5. Shapes through the attention block

For a step of T tokens (`ref/model.py:55-66`):

```
h = rms_norm(x)              [T, 1024]
q = linear(h, q_proj)        [T, 2048] → [T, 16, 128]
k = linear(h, k_proj)        [T, 1024] → [T,  8, 128]
v = linear(h, v_proj)        [T, 1024] → [T,  8, 128]
    per-head norm and RoPE on q and k            (lesson 5)
a = attention(q, k_all, v_all)                   (lesson 6)
                             [T, 2048]   k_all, v_all are [S, 8, 128]: every position so far
o = linear(a, o_proj)        [T, 1024]
x = x + o                    [T, 1024]
```

The GPU engine stacks the rows of `q_proj`, `k_proj` and `v_proj` into one 4,096-row matrix when it
loads them (`web/engine/weights.js:9-11`), so a single kernel computes all three (lessons 9 and 11).

## 6. Read it, then rebuild it

The code is one line, `linear` in `ref/layers.py:28`, plus the reshapes in `forward`
(`ref/model.py:56-58`). Copy `ref/layers.py` somewhere safe, delete the body of `linear`, write it again,
and then, without looking, write down the shape of every array in section 5. Check with:

```bash
./run 04
```

The checker runs layer 0's q, k and v projections on the 143-token prompt, compares them with Hugging
Face, and checks that q is 2,048 wide and k and v are 1,024 wide.

<details>
<summary>Hints (open only if you're stuck)</summary>

- The weight is [out, in] and x is [T, in]. Which product has matching inner sizes?
- If q comes out [T, 1024], you multiplied by the wrong matrix or the wrong side.
- `x @ w.T` and `(w @ x.T).T` give the same numbers; the first reads more naturally.

</details>

## 7. Check your understanding

Answer these in your own words. Short answers are fine.

1. `o_proj.weight` is [1024, 2048]. Which axis is the input? What is the shape of its input for a 24-token
   prompt?
2. Query head 13 reads which KV head? Which rows of `k_proj.weight` produce that head?
3. In one layer, how many numbers do the attention matrices hold, and how many the MLP matrices? Which
   costs more to read per token?
4. Why is the [out, in] layout convenient when one thread or one group of threads computes one output?
5. Interview: why does Qwen3 use grouped-query attention? Say what `k_proj` and `v_proj` would look like
   with ordinary multi-head attention, how many numbers that would add, and what else would double.

# Lesson 3: RMSNorm

## 1. What it does

The **root-mean-square** (RMS) of a vector is the square root of the mean of its squared entries. It is
the vector's typical size, whatever the signs. **RMSNorm** divides a vector by its RMS, so the result has
RMS 1, then multiplies each entry by a learned **weight** (one number per entry, also called the gain):

```
rms = sqrt( (x[0]² + x[1]² + … + x[1023]²) / 1024  +  eps )
y[i] = x[i] / rms * weight[i]
```

`eps` is a tiny constant that keeps the division safe if `x` is all zeros. Qwen3 uses
`rms_norm_eps = 1e-6` from `config.json`.

The older **LayerNorm** first subtracts the vector's mean and adds a learned bias at the end. RMSNorm
skips both. That is one reduction instead of two and one weight vector instead of two, and it works as
well in practice, so most recent LLMs use it.

## 2. A worked example on real numbers

Token 8 of the chat prompt from lesson 2 is " France". Its embedding row goes into layer 0's first norm,
`model.layers.0.input_layernorm.weight`:

| Step | Value |
| --- | --- |
| mean of x² over 1,024 entries | 0.000714 |
| rms = sqrt(0.000714 + 0.000001) | 0.026734 |
| x[0..3] | 0.00038, −0.01672, 0.03064, 0.05347 |
| x / rms | 0.0141, −0.6256, 1.1461, 1.9999 |
| weight[0..3] | 0.1357, 0.7070, 0.5898, 0.7266 |
| y = x / rms · weight | 0.0019, −0.4423, 0.6760, 1.4531 |

Check one by hand: 0.05347 / 0.026734 = 1.9999, and 1.9999 × 0.7266 = 1.4531.

Notice that eps is not always negligible. Embedding rows are small, so here eps is 0.14% of the mean
square, and `x / rms` comes out with RMS 0.9993 rather than 1. Hugging Face puts eps in the same place
(inside the square root), so the numbers still agree to about 1e-7.

## 3. Why the model needs it

Each layer adds its results onto a running vector, the **residual stream** (lesson 8). That vector grows a
lot on the way through the 28 layers. Its RMS for the last token of the same prompt:

| After | embedding | layer 0 | layer 4 | layer 9 | layer 14 | layer 19 | layer 23 | layer 26 | layer 27 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RMS | 0.031 | 0.21 | 0.46 | 0.88 | 1.65 | 4.07 | 9.91 | 17.53 | 10.90 |

Without a norm, the attention and MLP matrices would see inputs whose size changes by a factor of 500
from the first layer to the last. With it, every block reads a copy with RMS 1, times the learned weight.
The weights take over the job of setting the scale, and they differ a lot from layer to layer: the mean
of layer 0's `input_layernorm.weight` is 0.17, layer 27's is 14.55 (largest entry 69.5).

Qwen3 normalizes the **input** of each block and adds the block's output to the un-normalized stream.
This is called **pre-norm**:

```
x ──┬──────────────────────────────►(+)──► x
    └─► RMSNorm ─► attention or MLP ─┘
```

The stream itself is never normalized until the very end, so a block can't erase what earlier blocks
wrote, and during training the gradient has a clean path through the additions.

## 4. Where it appears, and the code

One function, `rms_norm` (`ref/layers.py:15`), serves every norm in the model:

| Weight | Size | How many | Used at |
| --- | --- | --- | --- |
| `input_layernorm` | 1,024 | 28 | before attention, `ref/model.py:55` |
| `post_attention_layernorm` | 1,024 | 28 | before the MLP, `ref/model.py:68` |
| `self_attn.q_norm`, `self_attn.k_norm` | 128 | 28 each | each head of q and k (lesson 5), `ref/model.py:59` |
| `model.norm` | 1,024 | 1 | after the last layer, `ref/model.py:78` |

The body is three lines:

- `ref/layers.py:21` converts to float32, so the sum of squares is never done in a narrower type.
- `ref/layers.py:22` takes the mean of squares over the **last axis** with `keepdims=True`. For an input of
  shape [T, 1024] that gives [T, 1]: one RMS per token, shaped so it divides every entry of its row.
- `ref/layers.py:23` divides and multiplies by the weight, which broadcasts across the rows.

Because it works on the last axis only, the same call normalizes a [T, 1024] hidden state or a
[T, 16, 128] block of attention heads, one head at a time.

On the GPU there is no separate norm pass. RMSNorm is folded into the next matrix kernel: it multiplies
x by the weight while loading it, adds up x² on the side, and scales each finished dot product by 1/rms
(`stageInput` and `matvecFast` in `web/engine/kernels.js`, lesson 12).

## 5. Read it, then rebuild it

Copy `ref/layers.py` somewhere safe, delete the body of `rms_norm`, and write it again from this page.
Check with:

```bash
./run 03
```

The checker runs layer 0's first norm on the 143-token prompt and compares it with Hugging Face. It also
feeds random rows through with weight = 1 and checks that each comes out with RMS 1.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `np.mean(x * x, axis=-1, keepdims=True)` is the mean square of each row, shape [..., 1].
- eps goes inside the square root, added to the mean square.
- Don't subtract the mean: that would be LayerNorm.
- If you get a shape error, you probably dropped `keepdims=True`.

</details>

## 6. Check your understanding

Answer these in your own words. Short answers are fine.

1. What two things does LayerNorm do that RMSNorm skips?
2. Why does `rms_norm` need `keepdims=True`? What goes wrong for a [24, 1024] input without it?
3. For " France", the mean square was 0.000714. If eps were 1e-3 instead of 1e-6, what RMS would
   `x / rms` have? Why would that hurt small embedding rows more than the later, larger hidden states?
4. Interview: why does Qwen3 normalize the input of each block (pre-norm) instead of the residual stream
   itself? Use the RMS table in section 3 in your answer.

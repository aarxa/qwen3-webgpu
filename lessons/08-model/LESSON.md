# Lesson 8: The whole model, and generating text

## 1. One forward pass

Lessons 2 to 7 built every part. `Qwen3.forward` (`ref/model.py:36`) puts them in order:

```
token ids [T]
  │  embedding lookup                                       [T, 1024]    ref/model.py:48
  ▼
x ─► 28 × ┌─ h = RMSNorm(x)                 input_layernorm               ref/model.py:55
          │  q, k, v projections, q/k norm, RoPE, cache                   ref/model.py:56-63
          │  a = attention(q, cache) ; o = o_proj(a)                      ref/model.py:64-65
          │  x = x + o                       residual add                 ref/model.py:66
          │  h = RMSNorm(x)                 post_attention_layernorm      ref/model.py:68
          │  m = MLP(h)                                                   ref/model.py:69
          └─ x = x + m                       residual add                 ref/model.py:70
  │  final RMSNorm (model.norm)                             [T, 1024]    ref/model.py:78
  ▼
scores = x @ tableᵀ                                         [T, 151936]  ref/model.py:81
```

The vector `x` that every block adds to is the **residual stream**. Blocks read a normalized copy of it
and write back by adding, so each layer makes a small change instead of replacing everything. Lesson 3
showed it growing from RMS 0.031 after the embedding to 17.53 after layer 26; `trace.py` prints all 28.

Two things happen once per call rather than once per layer: the RoPE tables for this call's positions
(`ref/model.py:45-46`), and `cache.length += T` after the last layer (`ref/model.py:77`), because all 28
layers append the same positions.

## 2. Scores, and the tied output table

After the final norm, each position's vector is compared with every row of a [151936, 1024] table: one dot
product per vocabulary entry. The results are the **logits**, one unnormalized score per token. Softmax
would turn them into probabilities, but greedy decoding only needs the largest.

Qwen3-0.6B **ties** its tables (`"tie_word_embeddings": true`): the output table is the embedding table. A
token's score is the dot product of the final vector with that token's own input row, so "which token
does this vector look most like". Tying saves 155,582,464 numbers, 311 MB in bf16.

The file stores both `model.embed_tokens.weight` and `lm_head.weight`, byte for byte identical.
`ref/model.py:31` uses `lm_head.weight` when it is present, so the NumPy model holds two equal copies. The
GPU engine skips `lm_head.weight` and uses the embedding buffer for both jobs (`web/engine/weights.js:38`,
`web/engine/model.js:354`).

Scores at the last position of the chat prompt from lesson 2:

| Token | Id | Score | Probability |
| --- | --- | --- | --- |
| `The` | 785 | 28.11 | 0.997 |
| `Paris` | 59604 | 21.50 | 0.001 |
| `Le` | 2304 | 21.00 | 0.001 |
| `France` | 49000 | 20.81 | 0.001 |
| `La` | 8747 | 18.99 | 0.000 |

## 3. Generating: prefill, then decode

`generate` (`ref/model.py:83`) is a loop around `forward`:

1. **Prefill.** Run the whole prompt in one call (T = 24). This fills the cache with 24 positions. Only
   the last row of scores matters: it predicts the first new token (`ref/model.py:86`).
2. **Decode.** Pick the best token (`np.argmax`, `ref/model.py:89`). If it is a stop token, finish.
   Otherwise keep it, and run just that one token (T = 1) with the cache (`ref/model.py:95`). Repeat.

Always taking the highest score is **greedy decoding**. It is deterministic, so it can be compared with
Hugging Face token for token. Every step of the example, as `trace.py` prints it:

| Step | Fed in | Picked | Score | Runner-up | Score | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | (the 24-token prompt) | `The` | 28.11 | `Paris` | 21.50 | 6.61 |
| 1 | `The` | ` capital` | 28.89 | ` Capital` | 18.88 | 10.01 |
| 2 | ` capital` | ` of` | 26.91 | ` city` | 18.84 | 8.07 |
| 3 | ` of` | ` France` | 28.61 | `France` | 18.25 | 10.36 |
| 4 | ` France` | ` is` | 29.03 | ` in` | 16.33 | 12.70 |
| 5 | ` is` | ` Paris` | 20.73 | ` **` | 14.83 | 5.90 |
| 6 | ` Paris` | `.` | 28.80 | `,` | 17.88 | 10.91 |
| 7 | `.` | `<\|im_end\|>` | 34.99 | `</think>` | 21.50 | 13.49 |

The gaps here are wide, but not always. In the haiku test the gap at step 2 is 0.032, so a tiny rounding
difference could flip the choice there. That is why `./run 08` accepts a different token only where
Hugging Face's own top two scores are within 1e-3 of each other (`checks/check_08.py:41-43`).

## 4. Stop tokens

`generate` stops at either of two ids, the same pair as `eos_token_id` in `generation_config.json`:

- **151645 `<|im_end|>`**: end of a chat turn. The model closes its answer the way every turn in the
  template is closed (lesson 2).
- **151643 `<|endoftext|>`**: end of a document, for raw text without a template.

The stop token is not added to the output and is not fed back in. If neither comes, the loop ends after
`max_new_tokens`. The raw-text test (" The quick brown fox …") never stops on its own: greedy decoding
falls into a loop and writes " fox is a character in the story. The quick brown" over and over until the
30-token limit.

## 5. What one token costs

Every weight is used once per new token: 596,049,920 numbers, 1.19 GB in bf16. RESULTS.md measures the
16-bit GPU engine at 187 tokens/s reading 1,192 MB per token. For the NumPy model, `trace.py` prints the
time of every call. The 24-token prefill costs much less per token than a decode step, because a call with
many tokens reads each weight once and uses it for all of them. Decoding has no such reuse, so its speed
is set by how fast the weights can be read (lesson 11).

To try your own question:

```bash
python3 -m ref.model "Why is the sky blue?"
```

The GPU engine runs the same steps as a fixed list of dispatches per token (`web/engine/model.js`,
lesson 10). It also picks the token on the GPU (`argmax1` and `argmax2`, `web/engine/kernels.js:512`
and `:571`), so the CPU only reads back token ids, and it stops on the same two ids
(`web/engine/model.js:21`).

## 6. Read it, then rebuild it

```bash
python3 lessons/08-model/trace.py
python3 lessons/08-model/trace.py "Name three primary colors."
```

Then copy `ref/model.py` somewhere safe, delete the bodies of `forward` and `generate` (keep `__init__`,
`new_cache` and `main`), and write them again from lessons 2 to 7 and this page. Check with:

```bash
./run 08
```

For each of the four test prompts the checker compares layer 0's output, all 28 layer outputs at the last
position, the scores at every prompt position (the top token must be right everywhere), and greedy
generation, token for token, with Hugging Face.

<details>
<summary>Hints (open only if you're stuck)</summary>

- Positions start at `cache.length`. Build the RoPE tables once, before the layer loop.
- Add T to `cache.length` after the loop, not inside it.
- The checker reads `capture["layers"]`: a list holding x after each layer.
- In `generate`, only `logits[-1]` matters. Check for a stop id before appending.

</details>

## 7. Check your understanding

Answer these in your own words. Short answers are fine.

1. Why does `generate` only look at the last row of the scores?
2. Why does `cache.length` go up after the 28 layers and not inside the loop?
3. What does "tied embeddings" mean? How many bytes does it save for Qwen3-0.6B in bf16?
4. Interview: why does a 24-token prefill cost much less per token than decoding one token at a time?
   Which of the two is limited by memory bandwidth?
5. Interview: greedy decoding of the fox prompt repeats the same sentence forever. Why, and what would you
   change to avoid it?

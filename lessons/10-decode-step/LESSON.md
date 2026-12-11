# Lesson 10: One token as a fixed list of dispatches

## 1. A step is data

Generating one token is one **step**: embed the token, run 28 layers, score the vocabulary, pick the next
token, move to the next position. On the GPU each of those is one or more dispatches (lesson 09). The
engine writes the step down once, as a list, and replays the list for every token:

- `_op` (`web/engine/model.js:271`) records one dispatch as data: `{group, pipe, bg, x, y}`, meaning
  which job it belongs to (for the profiler), which kernel, which bind group, how many workgroups.
- `_buildStep` (`model.js:322`) walks the model and calls `_op` for every kernel. `rows()` (`model.js:331`)
  turns a matrix's row count into a workgroup count for the chosen matrix kernel (lesson 11).
- `_steps` (`model.js:307`) caches each list under a key made of the options that change it:
  `matvec|fused|lens|kv16|head|capture|body|short`. The caller passes the step's position, and `short`
  says whether it is low enough for the one-job attention (lesson 12, section 8).
- `_encodeOps` (`model.js:294`) replays a list: `setPipeline`, `setBindGroup`, dispatch, nothing else.

Nothing in the list names a position or a token. Everything that changes from one token to the next lives
in GPU buffers, which is what lets the CPU queue many identical steps without stepping in between.

How long is the list? With fusion off a layer takes 18 dispatches; with it on, 7 (lesson 12 shows which
kernels merge), and 5 while the conversation is under 1,024 positions, when attention runs in one job. Per token there are also the embedding, the output scores (plus a final norm when
unfused), 3 to pick the token and 1 `advance`:

```
unfused:  1 + 28 × 18 + 1 + 1 + 3 + 1 = 511        fused:  1 + 28 × 7 + 1 + 3 + 1 = 202
                                                   one-job attention:  1 + 28 × 5 + 1 + 3 + 1 = 146
```

At 8 bits and 128 positions, the 202 dispatches took 3.38 ms (RESULTS.md section 3); the 146 take about
0.37 ms less (the same section, the two measured back to back).

**The KV cache format** is one of the things in the key. `options.kv16` (`model.js:16`, on by default)
stores keys and values as 16-bit floats, so attention reads half the bytes; the five kernels that touch the
cache come in two versions (lesson 12). `_kv(kv16)` (`model.js:240`) makes each format's buffers the first
time it is used: 28 layers × 2 × 2,048 positions × 1,024 numbers × 4 bytes = 469,762,048 bytes (470 MB),
or 235 MB at 16 bits. A cache can't change format halfway through a sequence, since the positions already
written would be read wrongly, so `_setState` (`model.js:426`) fixes the format at the start of each
sequence. The dispatch counts don't change. The ladder in RESULTS.md section 2 uses the 32-bit cache; the
profiles and prompt timings use the 16-bit cache, and section 3 compares the two at 2,000 positions.

## 2. The state lives on the GPU

`State` (`web/engine/kernels.js:22`) is five numbers in a 32-byte buffer: `pos`, `prompt_len`,
`temperature`, `seed`, `min_p`. The CPU writes it once per sequence (`_setState`); after that only the GPU
changes it. Kernels read `state.pos` to find the token to embed, the RoPE row and the cache slot to write,
and how many positions attention covers. The last kernel of every step moves it on (`kernels.js:633`,
shown with the sizes filled in):

```wgsl
fn main() {
  state.pos = state.pos + 1u;
  let n = state.pos + 1u;          // positions the next step's attention covers
  args[0] = 8u;   args[1] = (n + 63u) / 64u;   args[2] = 1u;    // three-kernel attention
  args[4] = 8u;   args[5] = (n + 31u) / 32u;   args[6] = 1u;    // chunked attention, 16 bytes in
}
```

The chosen token takes the same path: `argmax2` writes it into `tokens[pos + 1]` (`kernels.js:629`), and
the next step's embedding reads `tokens[pos]` after `advance`. During the prompt those slots already hold
the prompt's ids, written by the CPU.

```
step at position p:  embed tokens[p] → 28 layers (cache row p) → scores → argmax2 writes tokens[p+1]
                     → advance: pos = p + 1, args sized for p + 2 positions
```

## 3. Indirect dispatch: attention sized on the GPU

In a decode step every kernel has a fixed workgroup count except attention, whose work grows with the
context. A normal
`dispatchWorkgroups(x, y)` bakes the count into the command buffer. `dispatchWorkgroupsIndirect(buffer,
offset)` (`model.js:299`) reads (x, y, z) as three u32s from a GPU buffer when the dispatch runs. The
`args` buffer (`STORAGE | INDIRECT`, `model.js:104`) holds two such slots:

```
word:     0     1            2   3  │  4     5            6   7
value:    8     ⌈n / 64⌉     1   -  │  8     ⌈n / 32⌉     1   -
          attnScores, offset 0      │  attnPartial, offset 16 (model.js:371)
          8 KV heads × 64 positions │  8 KV heads × 32-position chunks
```

At 128 positions that is 8 × 2 = 16 workgroups for the three-kernel version and 8 × 4 = 32 for the
chunked one; at 2,000 positions, 8 × 32 = 256 and 8 × 63 = 504. The other attention kernels (`softmax`,
`attnValues`, `attnCombine`) have a fixed grid of 16 heads and loop over `state.pos + 1` positions inside.
`_setState` fills both slots for the starting position (`model.js:437`); `advance` refreshes them.

Why not have the CPU write the size? `queue.writeBuffer` runs between command buffers, never between two
dispatches of the same one, and one command buffer here holds 4 tokens. And the CPU can't know the next
token at all without waiting to read it back.

## 4. The generate loop

`_submit(steps, from, count)` (`model.js:442`) encodes a list of steps into one compute pass, appends a
copy of `count` token ids into a staging buffer, submits, and returns the `mapAsync` promise. `generate`
(`model.js:683`) keeps several of these in flight: with `gpuLoop` on, **batch 4, depth 3**
(`model.js:720`), so up to 3 command buffers of 4 tokens are queued and the GPU always has the next one.
Each readback is 16 bytes of token ids, never the 607,744 bytes (151,936 × 4) of scores.

```
wait for every token (batch 1, depth 1):
GPU  [token 1]                [token 2]                [token 3]
CPU           map → JS → encode → submit   map → JS → encode → submit       (GPU idle meanwhile)

gpuLoop (batch 4, depth 3):
GPU  [t1 t2 t3 t4][t5 t6 t7 t8][t9 t10 t11 t12][t13 ...
CPU               ↑ reads t1–t4 and queues t13–t16 while the GPU keeps working
```

The ladder in RESULTS.md section 2 measures exactly this switch, with identical one-thread-per-row
kernels. At 8 bits, 128.6 → 152.7 tokens/s, that is 7.78 → 6.55 ms per token: 1.23 ms per token was the
GPU waiting. At 16 bits the gap is 1.20 ms and at 4 bits 1.36 ms, about the same in every format, because
it is a fixed cost per round trip, not per byte. When a stop token arrives, the batches already queued
still run and their tokens are dropped.

**The prompt.** All prompt positions must go through the layers (to fill the KV cache) before the first
new token. There are two ways:

- **Batched** (the default when subgroups exist; `_prefillBatched`, `model.js:535`): 256 positions at a
  time with matrix × matrix kernels (lesson 16). Afterwards `_setState(P - 1)` and one step with
  `{head: true, body: false}` (no embedding or layers: 5 dispatches, fused) pick the first new token from the
  hidden state the batch left in `x`.
- **One position at a time** (`model.js:726`): the decode step itself, with the scores and token pick only
  on the last position (142 dispatches per prompt position, 198 past 1,024 positions). It is submitted in
  slices of 64 steps per command buffer, so no single GPU job runs for seconds: the 143-token `chat_long`
  prompt goes as 64, 64 and 15. At 8 bits, about 2.5 ms per position: 2,595 ms for 1,024 tokens
  (`results/raw/bench-q8.json`), against 2,894 ms before the one-job attention (RESULTS.md section 6).

With `kvCache` off, every new token reruns the whole sequence from position 0 (`model.js:704`): 11.5
tokens/s at 8 bits instead of 318 (RESULTS.md section 2).

## 5. Picking the next token

The scores are 151,936 floats. `argmax` over them is a **reduction**: many values in, one out. One
workgroup can't do it fast, and workgroups can't wait for each other inside a dispatch, so it takes three
dispatches over chunks of `ARGMAX_CHUNK` = 1,024 scores, ⌈151,936 / 1,024⌉ = 149 chunks:

1. `chunkMax` (`kernels.js:525`): 149 workgroups of 256 threads, 4 scores per thread, a tree max in
   workgroup memory. Writes each chunk's maximum.
2. `argmax1` (`kernels.js:542`): every workgroup first reduces the 149 chunk maxima to the overall top
   score (redundant work, but only 149 numbers), sets the min-p cutoff, then finds its chunk's best
   (value, id). Ties go to the lower id.
3. `argmax2` (`kernels.js:601`): one workgroup reduces the 149 pairs and writes `tokens[pos + 1]`.

The separate `chunkMax` pass exists because min-p needs the overall top score before any chunk can filter,
and the end of a dispatch is the only point where every chunk is done.

**Greedy** (temperature 0): the highest score wins. **Sampling** uses the **Gumbel-max trick**: add noise
`g = −log(−log u)`, with `u` uniform in (0, 1), to each `score / T` and take the argmax. That picks token
i with probability exactly `softmax(score / T)[i]`, with no `exp` over 151,936 entries, no sum, no sort.
The noise comes from a hash (`gumbel`, `kernels.js:556`): `pcg(i ^ pcg(seed ^ pcg(pos)))`. Its top 24
bits `h` give `u = (h + 0.5) / 2²⁴`, never exactly 0 or 1. Same seed, same text.

**Min-p** drops every token whose probability is below `min_p` times the top token's. Since
`p_i / p_top = exp((s_i − s_top) / T)`, that is `s_i < s_top + T · ln(min_p)` (`kernels.js:574`). With the
page's defaults, T = 0.7 and min-p = 0.05, the cutoff is the top score − 2.097.

**Valid ids.** The score table has 151,936 rows but the tokenizer has 151,669 tokens (151,643 regular + 26
special). The other 267 rows are padding with no text. `VALID` (`model.js:49`) keeps the sampler below
151,669; the page and the benchmark pass the tokenizer's size, while `web/test.js` leaves the default, the
full 151,936.

## 6. Read it, then rebuild it

The finished code: `advance` (`web/engine/kernels.js:633-647`) and `argmax2` (`kernels.js:601-630`).
Copy `kernels.js` somewhere safe, delete the body of both WGSL `main` functions (keep the bindings), and
write them again from sections 2 and 5. From the project root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open <http://localhost:8765/web/test.html?format=q8>. Every line must be a ✓, ending in "all 128 checks
pass" on a GPU with 32-wide subgroups. The failures tell you where to look:

- `argmax2` wrong: the layer and score checks pass (they are read before any token is chosen), and the
  greedy-token checks fail.
- `advance` not moving `pos`: everything fails in the one-position-at-a-time setups, and the greedy
  tokens fail in the batched ones.
- `advance` moving `pos` but writing wrong sizes: short prompts can still pass, because one attention
  workgroup covers 32 or 64 positions. `chat_long`, 143 positions, fails.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `advance` runs as a single thread. Leave words 3 and 7 of `args` alone.
- Ceiling division with integers: `(n + 63u) / 64u`. `n` is the new `pos + 1`.
- `argmax2`: each of 256 threads scans the 149 pairs with stride 256, then a tree over workgroup memory.
  Compare values first, and on a tie keep the lower id, exactly like `argmax1`.
- The token goes to `tokens[state.pos + 1u]`: `advance` runs after `argmax2`.

</details>

## 7. Check your understanding

1. Count the dispatches of one unfused layer and one fused layer, and get 511 and 202.
2. Interview: why does keeping the loop on the GPU help even though the kernels are identical? Use the
   ladder's numbers to estimate the cost of one CPU round trip.
3. Why does attention need `dispatchWorkgroupsIndirect` while the matrix kernels don't? What would it
   cost to always dispatch for 2,048 positions and let the extra workgroups return at once?
4. Interview: explain the Gumbel-max trick. Why is it a better fit for a GPU than computing a softmax and
   sampling from the cumulative sum?
5. Why does the 16-bit KV cache setting only take effect at the start of a sequence, and what would go
   wrong if a running conversation switched?

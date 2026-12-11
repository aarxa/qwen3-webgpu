# Lesson 12: Kernel fusion, and attention split along the context

## 1. Why fewer dispatches help

A **dispatch** is one launch of one GPU kernel. Each costs time even if it does almost nothing: start the
workgroups, wait for the last one, make the results visible to the next kernel. The `advance` kernel
(one thread, a few stores) still takes about 1 µs per token (RESULTS.md section 3).

**Fusion** means doing two or more jobs in one kernel, so the in-between value never makes a round trip
through memory and the extra dispatch disappears. With fusion off, one layer takes 18 dispatches; with it
on, 7 (`_buildStep`, `web/engine/model.js:322`):

| Unfused (18 per layer) | Fused (7 per layer) |
| --- | --- |
| rmsnorm, Q, K, V | Q/K/V matrix with the norm folded in |
| head norm on q, head norm on k, copy k and v into the cache | `qkNormRopeStore` |
| `attnScores`, `softmax`, `attnValues` | `attnPartial`, `attnCombine` |
| output projection, residual add | output projection that adds into x |
| rmsnorm, gate, up, `siluMul` | gate/up matrix with the norm and SiLU folded in |
| down projection, residual add | down projection that adds into x |

Per token: 1 embedding + 28 × 18 + final norm + output scores + 3 to pick a token + `advance` = **511**.
Fused: 1 + 28 × 7 + 1 + 3 + 1 = **202**. One switch, `fused` (`model.js:12`), turns on both the fused
kernels and the split attention. A second, `shortAttn` (section 8), does three of the seven in one while the
conversation is short: 5 per layer, **146** per token.

## 2. Folding RMSNorm into the next matrix

RMSNorm (lesson 03) is `x ⊙ w / r`, where `r = sqrt(mean(x²) + ε)` and `⊙` means element by element.
The next matrix computes `y = W · (x ⊙ w / r)`. Because `1/r` is one number, it comes out of the sum:

```
y[n] = Σ_k W[n,k] · x[k] · w[k] / r  =  (1/r) · Σ_k W[n,k] · (x[k] · w[k])
```

So the kernel never needs `r` before it starts on the weights. Each lane multiplies its slice of x by `w`
as it loads it, adds up `x[k]²` for that slice, and applies `1/r` once at the end. The 32 lanes of a
subgroup see all 1,024 values of x, so the sum of squares is one more `subgroupAdd`
(`web/engine/kernels.js:922-928`). Generated WGSL for the Q/K/V matrix (redundant work on 4 KB of x in
every subgroup, but cheaper than making workgroups wait for each other):

```wgsl
ss += dot(x0, x0) + dot(x1, x1) + ... + dot(x7, x7);         // this lane's part of Σ x²
let nw0 = nw[j * 4u + 0u]; x0 *= unpack8(nw0, 0u); ...      // x ⊙ w, as x is loaded; then the dot products
let inv = 1.0 / sqrt(subgroupAdd(ss) / f32(1024u) + 0.000001);
```

## 3. Epilogues, and one kernel for q/k norm, RoPE and the cache

An **epilogue** is extra work done on a result just before it is stored.
- **Residual add.** The output and down projections store `y[n] = y[n] + v` instead of `y[n] = v`
  (`kernels.js:901`), straight into x, so the `add` kernel (`kernels.js:480`) is gone.
- **SiLU(gate) · up.** Gate and up are one 6,144-row matrix. A subgroup computes gate row n and up row
  n + 3,072 together and stores only `g / (1 + exp(-g)) * u` (`kernels.js:898`).
- **`qkNormRopeStore`** (`kernels.js:332`): 32 workgroups of 128 threads, one thread per head dimension.
  Workgroups 0 to 15 normalize and rotate the query heads in place, 16 to 23 do the same to the key heads
  and write them into the cache at `state.pos`, 24 to 31 copy the value heads into the cache.

None of this saves many bytes (the normalized vector is 4 KB, the gate/up outputs 24 KB, next to 633 MB of
8-bit weights). It saves 309 dispatches per token. RESULTS.md section 2, rung "+ fused kernels,
split-context attention": 143 → 173 tokens/s at 16 bits (+21%), 182 → 236 at 8 bits (+30%), 212 → 276 at
4 bits (+30%). At 8 bits that is 5.51 → 4.24 ms per token; the attention rewrite below is a large part.

## 4. Attention, first version: three kernels, and an idle GPU

For one new token, attention (lesson 06) computes, per query head, scores against every cached key, a
softmax, and a weighted sum of the cached values. The first version is three kernels: `attnScores`
(`kernels.js:394`, one thread per position, grid (8 KV heads, ⌈n/64⌉)), `softmax` (`kernels.js:428`, one
workgroup per query head, three passes over n scores) and `attnValues` (`kernels.js:457`, one workgroup per
query head; thread d walks all n positions). The last two run **16 workgroups, whatever the context
length.** A GPU hides memory latency by keeping many workgroups in flight on every core, and 16 cannot fill
it. More context makes each loop longer but never adds workgroups, so most of the GPU sits idle.

## 5. Split along the context

`attnPartial` (`kernels.js:945`) cuts the positions into chunks of `ATTN_CHUNK` = 32 and gives every
(KV head, chunk) pair its own workgroup: 8 × 4 = 32 workgroups at 128 positions, 8 × 63 = 504 at 2,000.
More context now means more workgroups, which is what a GPU wants. Inside one workgroup of 128 threads:

```
scores:  4 threads per position, each a quarter of the 128-dim dot product (both query heads)
softmax: within the chunk only: max m, exp, sum l   (5-step trees over 32 scores)
values:  o = Σ exp(s_t − m) · v_t  over the chunk   (not yet divided by l)
writes:  o to `part`, and (m, l) to `ml`
```

`attnCombine` (`kernels.js:1042`) merges the chunks, one workgroup per query head. Why it is exact: with
`M` the largest chunk maximum, every term splits as `exp(s_t − M) = exp(m_c − M) · exp(s_t − m_c)`, so

```
softmax(s) · v = Σ_c exp(m_c − M) · o_c  /  Σ_c exp(m_c − M) · l_c
```

Worked example: 6 scores in 2 chunks of 3, with one-number values.

```
chunk A: s = [1, 2, 3]  v = [10, 20, 30]  m = 3  exp(s − m) = [0.135, 0.368, 1.000]  l = 1.503  o = 38.711
chunk B: s = [0, 4, 1]  v = [40, 50, 60]  m = 4  exp(s − m) = [0.018, 1.000, 0.050]  l = 1.068  o = 53.720
merge:   M = 4    weights exp(3 − 4) = 0.368 for A, exp(4 − 4) = 1 for B
         L = 1.503 × 0.368 + 1.068 = 1.621      O = 38.711 × 0.368 + 53.720 = 67.961
         answer = O / L = 41.92                 one softmax over all six scores: 41.92
```

Every `exp` takes a number ≤ 0, so nothing can overflow. Positions past the end of the context get the
score −3.0e38, whose `exp` is 0 (`kernels.js:1003`). The only difference from one big softmax is the order
of the float additions. This is the **flash-decoding** idea. Each token `advance` (`kernels.js:633`) writes
(8, ⌈n/64⌉) at byte 0 of `args` and (8, ⌈n/32⌉) at byte 16, and `attnPartial` is launched with
`dispatchWorkgroupsIndirect` at offset 16, so its grid grows on the GPU with no CPU help.

**Measured** (RESULTS.md section 3, 8-bit). At 128 positions attention took 1.41 ms per token with three
kernels and a 32-bit cache; split, it takes 0.30 ms (measured with the 16-bit cache of section 6). With a
32-bit cache at 2,000 positions it takes 2.38 ms. The cache is then 28 layers × 2,000 × 2 × 1,024 × 4 bytes
= 459 MB, so attention runs at 193 GB/s, 71% of the 273 GB/s peak. It is now **bandwidth-bound**: a faster
kernel can't help much, fewer bytes can.

## 6. A 16-bit KV cache

With `kv16` on (the default, `model.js:16`), every cached number is a **float16**: 1 sign, 5 exponent and
10 mantissa bits. `pack2x16float(vec2(a, b))` puts `a` in the low half of a u32 and `b` in the high half,
exactly a little-endian float16 array, and `unpack2x16float` reads a pair back. Helpers `kvType`, `kvLoad4`
and `kvLoad1` (`kernels.js:253-259`) hide the format, so the attention kernels' bodies don't change.
Only the writers change, because packing needs both numbers of a pair in one thread. In `kvStore`
(`kernels.js:308`) each of 512 threads packs one pair of keys and one of values. In `qkNormRopeStore`,
threads d < 64 pack the value heads the same way. A key, though, exists only in registers after norm and
RoPE, one number per thread, so neighbors meet in workgroup memory first (`kernels.js:377-382`):

```wgsl
kp[d] = r;
workgroupBarrier();
if (d < 64u) {
  kc[(p * KVW + (g - 16u) * 128u) / 2u + d] =
      pack2x16float(vec2<f32>(kp[2u * d], kp[2u * d + 1u]));
}
```

`_kv(kv16)` (`model.js:240`) allocates each format on first use: 28 layers × keys and values × 2,048
positions × 1,024 numbers is 470 MB at 32 bits, 235 MB at 16. A cache can't change format halfway, so
`_setState` (`model.js:426`), which starts every sequence, fixes the format for it. Float16 rounding costs
at most 2⁻¹¹ ≈ 0.00049 relative error, and its largest value is 65,504; over the haiku and long prompts
(NumPy, 16-bit weights) the largest key is 518 and the largest value 85.

**Testing it** (`web/test.js:71-130`). `tools/make_kv16_keys.py` writes answer keys in `golden/kv16/<format>/`
from the NumPy model with `KVCache(round16=True)`, which rounds every key and value with
`astype(np.float16)`, round-to-nearest-even like `pack2x16float` on the test GPU. The greedy tokens match the
32-bit cache's on all 4 prompts in all 3 formats. Two things make the check subtle:

- Rounding is a step function. GPU and NumPy agree to about 1e-5 in float32, but a number at a rounding
  boundary can land on the neighboring float16, and such steps compound over 28 layers. So 16-bit setups
  get a 3e-3 layer bound instead of 1e-3 (scores and tokens keep the usual bar).
- A loose bound proves little. NumPy runs with a 16-bit and a 32-bit cache differ by 4.7e-5 to 9.9e-5 after
  layer 0 and up to 1.4e-3 after 28, so a GPU that never rounded would pass 3e-3. The sharp check is layer
  0: within 1e-4 of the 16-bit key **and** closer to it than to the 32-bit key. Typically 1e-6 against
  6e-5 (one run: 1.9e-6 against 6.9e-5); one number rounding the other way costs up to about 4e-5.

**Measured.** `web/bench.js` profiles 2,000 positions with both cache formats in one run (RESULTS.md
section 3, 8-bit). Attention reads 229 MB instead of 459 and takes 1.43 ms instead of 2.38; the whole token
goes from 5.35 to 4.33 ms, 187 → 231 tokens/s at that length. Halving the bytes didn't halve the time
(1.43 ms is 161 GB/s), because part of attention's cost doesn't grow with the context: at 128 positions it
takes 0.30 ms while reading only 15 MB. Take those 0.30 ms out of both, and the time that grows with
context went from 2.08 to 1.13 ms, 1.84×. Attention doesn't depend on the weight format: with the 16-bit
cache the 16- and 4-bit models measure 1.39 and 1.40 ms. At 128 positions (29 MB of cache at 32 bits)
there is little to gain.

## 7. Recording attention, and the attention sink

`lensCapture` (`kernels.js:1091`) runs after the three-kernel softmax, averages the 16 heads, and stores row
p (p + 1 numbers) at offset p(p + 1)/2, a triangle of up to `LENS_MAX` = 512 positions (14.7 MB for 28
layers). `recordAttention` (`model.js:568`) forces the three-kernel path (the split version never holds a
whole row of normalized scores) and reruns the conversation without output scores, after an answer.

It shows the **attention sink**: many heads send a large share of attention to token 0, whatever it
is. In the NumPy model, on the 33 tokens of the haiku prompt and its greedy answer, token 0 gets 3 to 5% of
each position's attention in layers 1 to 3, and 56 to 79% in layers 4 to 28. The page's "scale without
token 0" box rescales the shading so the other tokens stay visible.

## 8. Attention in one job, while the conversation is short

The split attention of section 5 gives every core work, which is what a long conversation needs. A short one
doesn't: at 128 positions its three dispatches per layer (`qkNormRopeStore`, `attnPartial`, `attnCombine`)
read 15 MB of cache in total and are mostly fixed cost, 84 dispatches taking 0.39 ms per token (RESULTS.md
section 3). `attnShort` (`kernels.js:1373`) does all three jobs in one dispatch, one workgroup of 512
threads per query head:

1. **Norm and RoPE, in one subgroup each.** Subgroup 0 handles q, subgroup 1 this position's k, subgroup 2
   copies v. A 32-lane subgroup holds a whole 128-number head, 4 numbers per lane, so the norm's sum of
   squares is one `subgroupAdd`. RoPE pairs number d with d ± 64, which sits in lane L ^ 16, one shuffle
   away (`kernels.js:1431`):

   ```wgsl
   let nrm = x * (1.0 / sqrt(subgroupAdd(dot(x, x)) / 128.0 + EPS)) * wn;
   let other = subgroupShuffleXor(nrm, 16u);
   let rot = select(nrm * c - other * s, nrm * c + other * s, lane >= 16u);
   ```

   The first head of each pair writes the new k and v into the cache (`kernels.js:1439`).
2. **Scores.** 4 lanes per position, each a quarter of the dot product, added up with two
   `subgroupShuffleXor`s. The newest position's k comes from workgroup memory, not the cache: the other
   head of the pair may still be writing it, and nothing orders two workgroups of one dispatch.
3. **One softmax over all positions.** `subgroupMax`, one number per subgroup into workgroup memory, a
   barrier, and every thread reads the 16 partial maxima. The sum goes the same way.
4. **Weighted sum of V.** Subgroup g takes positions g, g + 16, …, four loads at a time so they are in
   flight together; one more barrier adds up the 16 subgroups. The answer goes back over q in place, and on
   this path the output projection reads it from there (`model.js:385`).

That is four barriers. An earlier version reduced through workgroup memory the way `qkNormRopeStore` does,
about 30 barriers, and took 9.7 µs per layer at 128 positions. With every cache read taken out it still took
6.9 µs at 32 positions, so the barriers were the cost, not memory. With subgroups it took 6.4 µs (6.6 when
timed again next to the final version below, which takes 7.2).

With a 16-bit cache, the newest k and v are rounded to float16 before they are used, because every later
token will read them back rounded. The first version used them unrounded, and the layer-0 check of section 6
caught it: the first layer landed closer to the 32-bit answer key (7.4e-5 against 2.7e-5).

**No lane goes its own way before a subgroup operation.** On an RTX 3070 Ti under Direct3D 12, lanes
that took different sides of an `if` didn't always come back together, so a `subgroupAdd` or a shuffle
after one saw only some of the lanes (`results/nvidia-rtx-3070-ti.md`). So in the score loop every lane
loads a cached row, the real one or the last one for lanes past it, and `select` keeps the number only
where it counts; lanes past the end store into a spare slot instead of skipping the store. The 16-bit
rounding is the kernels' own `f16_bits`, nearest and ties to even on every GPU. When a model loads,
`attnShortFailures` (`selftest.js:228`) runs the kernel on random numbers at four positions, with both
cache formats, and compares with the CPU; if anything is off, the split attention runs instead. On the M4 Pro
all this costs 0.6 µs per layer at 128 positions, about 0.5% of a token.

**Which kernel, when.** The CPU knows the position of every step it queues (`model.js:736`), so it picks
the kernel per step (`_short`, `model.js:317`), and `_steps` keeps a list for each. Up to
`SHORT_MAX` = 1,024 positions (`kernels.js:1371`) it is this kernel; past that, the split one. On
the M4 Pro the one-job kernel is still well ahead at 1,023 positions, but its 16 workgroups can't spread a
long conversation over a big GPU's cores the way 8 × ⌈n/32⌉ workgroups can, so the cut-off stays where this
machine shows a clear win. It needs 32-wide subgroups; without them the split version runs at every length.

**Measured** (RESULTS.md section 3, 8-bit, the two settings alternated in one page). At 128 positions
attention and the q/k norm take 0.21 ms per token instead of 0.42, and decode goes from 293 to 317 tokens/s
(+8%). At 1,023 positions: 0.74 ms instead of 0.96.

## 9. Read it, then rebuild it

The finished code: `attnCombine` in `web/engine/kernels.js:1042-1080`, about 40 lines. Copy the file
somewhere safe, delete the body of the WGSL `main` (keep the bindings and constants), and write it again
from section 5. Check it from the project root with `python3 -m http.server 8765 --bind 127.0.0.1`, then
open <http://localhost:8765/web/test.html?format=q8>. The two "chunked attention" setups decode through your
kernel with both cache formats, and so does the 600-token prompt from position 300 on. (At these short prompts
the other fused setups use section 8's one-job attention.) Every line must be a ✓; with 32-wide subgroups the
last is "all 158 checks pass".

<details>
<summary>Hints (open only if you're stuck)</summary>

- One workgroup per query head `h`; thread `li` owns output dimension `li` (there are 128 of both).
- Chunks in use: `nc = (state.pos + CH) / CH`, which is ⌈(pos + 1) / 32⌉.
- Three steps: the max `M` of `ml[h * MAXCH + c].x`; each chunk's weight `exp(m_c − M)` kept in `wts[c]`
  while summing `l_c · weight`; then `o = Σ_c part[(h * MAXCH + c) * HD + li] * wts[c]`, over the sum.
- The `reduce` helper in the same file gives the max and the sum. Put a `workgroupBarrier()` before
  reading `red[0]` and before reusing `red`.

</details>

## 10. Check your understanding

1. Why is the chunked softmax merge exact, not an approximation? Where can it still differ in the last digits?
2. RMSNorm divides by a number that depends on all of x. How can the fused kernel start on the weights first?
3. Fusion barely changes the bytes read, yet the fused rung is 30% faster at 8 bits. Where did the time go?
4. With a 32-bit cache, attention at 2,000 positions runs at 193 GB/s. Would you spend a week on a faster
   kernel? What instead?
5. The 16-bit cache passes a 3e-3 bound over 28 layers. Why is that not enough to show the GPU rounds the
   cache the way NumPy does, and what does the layer-0 check add?
6. The one-job kernel scores the newest position from workgroup memory instead of the cache entry it has
   just written. Why can't it read that entry back? Why do only 4 of its barriers remain?

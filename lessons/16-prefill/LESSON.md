# Lesson 16: Batched prefill: the prompt as matrix × matrix

## 1. Why one position at a time is slow

Before the first new token, every prompt position has to go through all 28 layers to fill the KV cache.
This is **prefill**, and the wait is the **time to first token**. Done like decoding (lesson 10), each
position reads every layer weight again (467,927,040 bytes at 8 bits): about 2.8 ms per position, 2,894 ms
for a 1,024-token prompt.

But a prompt's positions are all known up front. Stack T of them as the rows of a matrix X, shape [T, K],
and every projection becomes one **matrix × matrix** product: `Y[t, n] = Σ_k X[t, k] · W[n, k]`. A
weight fetched once can now serve many positions. At 8 bits (1.0625 bytes per weight; a multiply-add is
2 FLOPs, floating-point operations):

```
                            uses per weight fetched    FLOPs per weight byte
decode, 1 position          1                          2 / 1.0625   ≈ 1.9
matmul, 64-position tiles   64                         128 / 1.0625 ≈ 120
ideal, all 256 at once      256                        512 / 1.0625 ≈ 482
```

Lesson 11 showed decode is **memory-bound**: the arithmetic units wait for bytes. With 64 to 256 uses per
weight the roles swap, and prefill becomes **compute-bound**: the time goes into the multiply-adds.

## 2. A batch on the GPU

`PREFILL_BATCH` = 256 positions (`web/engine/kernels.js:1083`). The batch's first position and size live
in a 16-byte buffer read by every prefill kernel as `struct Batch { p0: u32, T: u32 }` (`kernels.js:26`).
`_pre()` (`web/engine/model.js:420`) makes the activations with one row per position: `x` and the
normalized `xn` are [256, 1,024] floats, `qkv` [256, 4,096], `att` [256, 2,048], `gu` [256, 6,144] and
`act` [256, 3,072], 17,825,792 bytes in all. `_prefillOps` (`model.js:438`) lists one batch's
dispatches, cached like a decode step. Per layer there are 9 (grid sizes at T = 256):

| Kernel | Job | Workgroups |
| --- | --- | --- |
| `rmsnormRows` | norm before attention, one workgroup per position | 256 |
| `matmul` | Q/K/V: 4,096 outputs × 1,024 inputs | 64 × 4 |
| `qkNormRopeStore` (ROWS) | q/k norm, RoPE, write k and v to the cache at `p0 + t` | 32 × 256 |
| `attnPrefill` | causal attention, one subgroup per (position, KV head) | 256 × 8 |
| `matmul`, add | output projection, added onto `x` | 16 × 4 |
| `rmsnormRows` | norm before the MLP | 256 |
| `matmul` | gate and up together: 6,144 outputs | 96 × 4 |
| `siluMulRows` | SiLU(gate) · up | 12 × 256 |
| `matmul`, add | down projection, added onto `x` | 16 × 4 |

With `embedRows` before the layers and `copyLastRow` after, that is 1 + 28 × 9 + 1 = **254 dispatches for
256 positions**, against 198 per position one at a time, and no output scores (only the last position's
are needed, later). The last batch is usually partial, so sizes that depend on T are functions (`perT`,
`tiles`, `model.js:450`) that `_encodeOps(pass, ops, T)` (`model.js:254`) evaluates. The kernels check
`batch.T` too, since a 64-position tile can overhang the end.

## 3. `matmul`: one 64 × 64 tile per workgroup

`matmul` (`kernels.js:1152`). Workgroup (x, y) computes outputs `n0 .. n0 + 63` for positions
`m0 .. m0 + 63`. It walks along k in slices of 32, one quantization group:

1. **Load** (`kernels.js:1199-1213`). Thread `li` copies 8 consecutive k's (from `kb = (li % 4) · 8`) of row
   `r = li / 4`, from both X and W, into workgroup memory: `xs` and `ws`, each [32 k][64] floats, 8 KB.
   Weights are decoded to float32 on the way in (`w8`, `kernels.js:1184`). Every format brings 8 weights
   in one load: a `vec4<u32>` at 16 bits, a `vec2<u32>` at 8 bits, a `u32` at 4 bits.
2. **Multiply** (`kernels.js:1215-1222`), between two `workgroupBarrier()`s (the slice is complete; it isn't
   overwritten early). Thread (tx, ty) = (li % 16, li / 16) owns a strided 4 × 4 block (below). Per k it
   reads 4 values from `xs` and 4 from `ws` and does 16 multiply-adds into `acc`.

```
                 outputs   tx   tx+16   tx+32   tx+48
positions  ty               ■     ■       ■       ■
           ty+16            ■     ■       ■       ■       256 threads × 16 outputs = 64 × 64
           ty+32            ■     ■       ■       ■
           ty+48            ■     ■       ■       ■
```

In one k step, threads tx = 0, 1, 2, ... read neighboring words `ws[k·64 + tx]`, and threads with the same
ty read the same `xs` word. Workgroup memory is built from **banks** that serve different addresses in
parallel: neighboring words sit in different banks, and a word many threads read is broadcast once. With
contiguous blocks, neighboring threads would read words 4 apart, piling requests onto fewer banks.

At the end each thread stores its 16 results, skipping positions past `batch.T` (with `add`, onto `y`:
the residual adds). Each loaded weight serves 64 positions and each loaded x 64 outputs, but each position
tile reloads the weights and each output tile reloads X. At 8 bits and T = 256 that is 4 × 467,927,040 =
1.87 GB of weights per batch, about 19 GB/s over the 100 ms of matrix work (section 6). Add about 7 GB of
activation reads from arrays of 1 to 3 MB, small enough that much of it likely comes from cache, and it is
still only about 89 GB/s, a third of the 273 GB/s peak.

## 4. `attnPrefill`: attention with an online softmax

By now `qkNormRopeStore` (ROWS mode, position `batch.p0 + t`) has written this batch's keys and values
into the cache, so position p finds keys 0..p there. `attnPrefill` (`kernels.js:1243`) gives every
(position, KV head) pair a workgroup of 32 threads, one subgroup. Each lane holds 4 of the 128 dimensions
(a `vec4`) of the two query heads sharing the KV head, and of each key and value. One `subgroupAdd` per key
and query head finishes a dot product.

There is no room to store the scores, so the softmax is computed **online**: a running max `m`, a running
sum `l` and a running output `o`, rescaled whenever the max grows (`kernels.js:1276-1282`):

```wgsl
let sc = subgroupAdd(dot(q[g], k)) * 0.08838835;   // 1 / sqrt(128), filled in by the generator
let mn = max(m[g], sc);
let c = exp(m[g] - mn);                            // shrink what was summed under the old max
let e = exp(sc - mn);
l[g] = l[g] * c + e;
o[g] = o[g] * c + e * v;
m[g] = mn;
```

Worked example: three keys with scores 1, 3, 2 and one-number values 10, 20, 30.

```
key  score  max  c = exp(old max − max)  e = exp(score − max)  l        o
1    1      1    0                       1                     1        10
2    3      3    0.1353                  1                     1.1353   21.353
3    2      3    1                       0.3679                1.5032   32.390
o / l = 21.547          one softmax over [1, 3, 2], times [10, 20, 30]: 21.547
```

It is lesson 12's chunk merge with chunks of one key. The cost: position p walks p + 1 keys one after
another, so total attention work grows with the square of the prompt length. In the measured 256-position
batch it is 5.67 ms of 108.6 (section 6); later batches, whose positions see more keys, spend more.

## 5. Running the batches, and handing over to decode

`_prefillBatched` (`model.js:480`) loops over the prompt in steps of 256: write `[p0, T]` into the batch
buffer with `queue.writeBuffer`, encode the 254 dispatches, submit. A 600-token prompt goes as 256, 256 and
88. Rewriting one buffer between batches is safe because `writeBuffer` and `submit` run in queue order, so
each command buffer sees the numbers written just before it (between two dispatches of one command buffer
it would not work, lesson 10). One command buffer per batch also means no GPU job runs for seconds.

`copyLastRow` (`kernels.js:1307`) leaves the last position's hidden state in the decode buffer `x`. Then
`_setState(P - 1, ...)` and one step with `{head: true, body: false}` (`model.js:493-494`) write the first
new token to `tokens[P]` and `advance`; decoding goes on as in lesson 10. `_batched()` (`model.js:414`)
picks this path when `batchPrefill` is set, the KV cache is on, attention isn't being recorded, and
32-wide subgroups exist (`attnPrefill` needs them).

## 6. Measured

8-bit weights, 16-bit KV cache, M4 Pro, time to first token (RESULTS.md section 6, which also has the
other two formats):

| Prompt | One position at a time | Batched | Speed-up |
| --- | --- | --- | --- |
| 64 tokens | 189 ms | 32 ms | 5.9× |
| 256 tokens | 695 ms | 110 ms | 6.3× |
| 1,024 tokens | 2,894 ms | 506 ms | 5.7× |

One 256-position batch takes 108.6 ms: about 100 ms of `matmul` (Q/K/V 26.17, output projection 14.01,
gate/up 39.45 including the small `siluMulRows` kernel's time, down 20.40), 5.67 ms of attention, 1.81 ms
of q/k norm, RoPE and cache writes, and 0.58 ms of norms. A batch does 2 × 15,728,640 × 256 × 28 ≈ 225
GFLOP of matrix work: 2.15 to 2.30 TFLOPS per matrix (the output projection lowest), 2.25 overall. Only
the matrix FLOPs are counted, so the gate/up figure, whose time includes `siluMulRows`, reads slightly
low. Decoding, the same four matrices take 0.604 + 0.313 + 0.800 + 0.458 = 2.175 ms per token (RESULTS.md
section 3, 128 positions), so 557 ms for 256 tokens at 0.40 TFLOPS. The batch is 5.6× faster, in line with
the end-to-end gain.

Both batched setups in `web/test.js` (32- and 16-bit cache) match the 8-bit answer keys to about 5 × 10⁻⁶.
A 600-token prompt (two full batches and a partial one) is compared with the one-position-at-a-time path:
layers, scores and tokens.

## 7. What would make it faster

The matrix work runs at 2.25 TFLOPS. `web/gpucheck.html?peak` measures this GPU's 32-bit multiply-add
throughput at 6.0 TFLOPS (lesson 15), so `matmul` reaches 37% of it, and at about 19 GB/s of weights it
isn't waiting on memory either. It runs at the speed of the multiply loop. Per k step a thread does 16
multiply-adds for 8 workgroup-memory reads, and every 32 k's it also loads, decodes and stores a slice and
waits twice.

- **Bigger register tiles.** An 8 × 8 block per thread does 64 multiply-adds for 16 reads, twice the
  ratio, at the cost of 64 accumulators per thread (fewer threads resident). A 128-position tile also
  halves how often each weight is loaded and decoded. `xs` and `ws` already fill the default 16,384 bytes
  of workgroup memory (lesson 09), so a bigger tile needs a thinner k slice.
- **Subgroup matrix operations.** A whole subgroup multiplies small matrix tiles held in its registers,
  on hardware built for it. In WebGPU these are still an experimental extension.
- **The small jobs.** Fold each norm into the next `matmul` and SiLU into gate/up (lesson 12's tricks),
  and split attention along the keys as prompts grow; today they are under 10% of a batch.

## 8. Read it, then rebuild it

The finished code: the body of `attnPrefill`'s `main` (`web/engine/kernels.js:1258-1288`). Copy
`kernels.js` somewhere safe, delete that body (keep the bindings, `kc4`/`vc4` and `GROUP`), and write it
again from section 4. From the project root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open <http://localhost:8765/web/test.html?format=q8>. Your kernel runs in "batched prefill", "batched
prefill, 16-bit KV" and the 600-token checks; every line must be a ✓, ending in "all 128 checks pass".
For more, rewrite `matmul`'s multiply loop (`kernels.js:1215-1222`) from section 3.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `t = wid.x` is the batch row, `j = wid.y` the KV head, `p = batch.p0 + t`. Return if `t >= batch.T`.
- Counted in `vec4`s, a `qkv` row is 1,024, an `att` row 512 and a head 32. The original writes these
  as `${QKVW4}`, `${NQ4}` and `${HD4}`; plain numbers work for this model.
- Query head g, this lane: `qkv[t * 1024u + (j * GROUP + g) * 32u + lane]`. Key s of KV head j:
  `kc4((s * 8u + j) * 32u + lane)`, the same index for `vc4`.
- Start `m` at −3.0e38 and `l`, `o` at 0. Loop `s` from 0 to p inclusive. Write
  `o[g] / l[g]` to `att[t * 512u + (j * GROUP + g) * 32u + lane]`.

</details>

## 9. Check your understanding

1. Work out the FLOPs per weight byte for decoding and for `matmul`'s 64-position tiles at 8 bits.
   Which resource limits each?
2. Why are some dispatch sizes functions of T, and why do the kernels still check `batch.T`?
3. Interview: the batch buffer is rewritten with `writeBuffer` before every batch. Why is that safe, and
   why couldn't decode use the same trick to tell each queued token its position?
4. Interview: `matmul` reaches 2.25 TFLOPS, 37% of the GPU's measured 6.0. What limits it, and what would
   you change first?
5. Would 4-bit weights make the batched prefill noticeably faster? Explain with section 3's numbers.

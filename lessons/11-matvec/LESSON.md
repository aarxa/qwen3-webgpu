# Lesson 11: Matrix × vector

## 1. Why decode is memory-bound

For one new token, every weight matrix multiplies one vector: `y[n] = Σ_k W[n,k] · x[k]`. Each weight is
read once and used once, for one multiply-add (2 floating-point operations, **FLOPs**). Per token that is
28 layers × 15,728,640 weights plus the 155,582,464-weight output table: 595,984,384 weights.

At 16 bits that is one FLOP per byte, far too little arithmetic to keep a GPU's arithmetic units busy, so
a token takes at least **bytes per token ÷ memory bandwidth**. On the M4 Pro (273 GB/s peak), with
`bytesPerToken` from `results/reference.json` and tokens/s from RESULTS.md section 1:

| Weights | Bytes per weight | Bytes per token | Ceiling | Measured | Of ceiling |
| --- | --- | --- | --- | --- | --- |
| 16-bit | 2 | 1,191,968,768 | 229 tokens/s | 194 | 85% |
| 8-bit | 1 + 2/32 (a 2-byte scale per 32 weights) | 633,233,408 | 431 | 318 | 74% |
| 4-bit | 0.5 + 2/32 (output table at 8-bit) | 413,032,448 | 661 | 386 | 58% |

At 318 tokens/s that is 2 × 595,984,384 × 318 ≈ 379 GFLOP/s of math: cheap. A matrix kernel's one job is
to stream weights at full bandwidth. (Left out: the embedding row, the norms, and the KV cache, lesson 12.)

## 2. A few GPU words

- **Subgroup.** Invocations run in fixed bundles that execute each instruction together, 32 wide on Apple
  GPUs and most others. WebGPU calls the bundle a subgroup, and each member a **lane**.
- **Coalesced load.** Memory is fetched in blocks (cache lines). When a subgroup's 32 lanes load
  neighboring addresses in one instruction, a few blocks serve them all. Far-apart addresses need a block
  each, and the rest of each block is wasted unless it is still in cache when it is needed.
- **Latency and occupancy.** A load takes a long time to come back, so many must be outstanding: bytes in
  flight = bandwidth × latency. They come from several independent loads per thread and from many resident
  subgroups. **Occupancy** is how many subgroups a core keeps resident; its registers are fixed, so a
  kernel that needs more registers per thread fits fewer subgroups.

## 3. Kernel 1: one thread per row

`matvecNaive` (`web/engine/kernels.js:91`), for 16-bit weights stored two per u32:

```wgsl
let n = g.x;                        // one invocation per output row
let base = n * K2;                  // K2 = K / 2 words per row
for (var j = 0u; j < K2; j++) {
  let u = W[base + j];
  acc += bf16lo(u) * xin[2u * j] + bf16hi(u) * xin[2u * j + 1u];
}
```

In one step of the loop, a subgroup's lanes read one word each from 32 different rows. For K = 1,024 the
rows are 2,048 bytes apart:

```
lane 0 → bytes      0..3        (row 0)
lane 1 → bytes  2,048..2,051    (row 1)
lane 2 → bytes  4,096..4,099    (row 2)      32 lanes, 32 different blocks: not coalesced
```

It also runs few threads (the output and down projections have 1,024 rows: 16 workgroups of 64), and each
walks a long loop alone (1,536 steps for down). `matvecNaiveQ` (`kernels.js:778`) is the same with 16-byte
loads; at 8 bits and K = 1,024 its rows are 1,024 bytes apart. With these kernels, whole tokens ran at 110,
97 and 73 GB/s at 16, 8 and 4 bits (RESULTS.md section 2, second rung).

## 4. Kernel 2: a team of threads per row

`matvecFast` (`kernels.js:138`) and `matvecQ` (`kernels.js:697`) use workgroups of 256 threads: 4 rows of
64 threads at 16 bits, 8 rows of 32 threads when quantized (one 32-weight group per thread per step).

1. **Stage the input** (`stageInput`, `kernels.js:119`): all 256 threads copy x into workgroup memory
   `xs` (12,288 bytes for K = 3,072) and wait at a barrier; later reads of x stay on-chip.
2. **Read each row side by side.** Lane j loads `W[base + j]` for j = lane, lane + 64, ...: a
   `vec4<u32>`, 16 bytes, 8 weights. In one step, lanes 0, 1, ..., 63 read bytes 0..15, 16..31, ...,
   1,008..1,023 of the row: one contiguous kilobyte, coalesced.
3. **Tree reduction.** Each thread puts its partial sum in `red[li]`; 6 halving steps (32, 16, ..., 1),
   each followed by `workgroupBarrier()`, leave the row's total in lane 0, which stores it.

A barrier must be reached by every thread of the workgroup, so `if (n < N)` wraps only the loop, never a
barrier (`kernels.js:154-166`). Measured, against kernel 1 with the loop already on the GPU (rung 3):
16-bit 93 → 143 tokens/s (+54%), 8-bit 153 → 182 (+19%), 4-bit 177 → 212 (+20%).

## 5. Kernel 3: subgroups

`matvecSG` (`kernels.js:874`) is a JavaScript function that writes the WGSL for one shape. It needs the
`subgroups` feature and 32-wide subgroups (`web/engine/model.js:35`); otherwise the engine uses kernel 2.

- One subgroup owns `RPS` whole rows (rows per subgroup). Lane `lane` takes 32-weight chunk
  `j = it·32 + lane` of each, for `it` from 0 to K / 1,024 − 1 (1 pass for q/k/v and gate/up, 3 for down).
- Each pass, the lane loads its 32 values of x (128 bytes) into registers once, for all its rows; x is 4 to
  12 KB, so those loads mostly come from cache. The weights stream from memory: 64 bytes per chunk at 16
  bits (4 loads), 32 at 8 bits, 16 at 4 bits.
- At the end, `subgroupAdd(a_r)` sums row r across the 32 lanes and lane r stores it. No workgroup memory,
  no barriers.

```
8-bit, K = 1,024, RPS = 2
row n0     [lane 0: 32 B][lane 1: 32 B] ... [lane 31: 32 B]    1,024 contiguous bytes
row n0 + 1 [lane 0: 32 B][lane 1: 32 B] ... [lane 31: 32 B]
x          [lane 0: x[0..31]][lane 1: x[32..63]] ...           in registers, used for both rows
```

The generated 8-bit Q/K/V kernel, shortened (`n0` is the subgroup's first row; one pass, as K = 1,024):

```wgsl
let j = it * 32u + lane;                         // this lane's chunk of every row
var x0 = xin[j * 8u + 0u]; ... var x7 = xin[j * 8u + 7u];
{ let a0_gi = (n0 + 0u) * 32u + j; let w0 = W[a0_gi * 2u]; let w1 = W[a0_gi * 2u + 1u];
  a0 += (dot(i8x4(w0.x), x0) + ... + dot(i8x4(w1.w), x7)) * scale_at(a0_gi); }
...                                              // the same for a1, row n0 + 1
{ let v0 = subgroupAdd(a0) * inv; if (lane == 0u) { y[n0 + 0u] = v0; } }
```

`subgroupAdd` adds over the lanes that reach it, so every lane runs the same loop with no early exit and
no `if (n < N)`: the row count must divide evenly, and here it always does. Measured (rung 5 against
rung 4): 16-bit 172 → 185 tokens/s (+7%), 8-bit 241 → 294 (+22%), 4-bit 273 → 351 (+28%).

## 6. Tuning: about 64 bytes per lane per step

`web/tune.html` (`web/tune.js`) times `matvecSG` on the five matrix shapes with 1, 2, 4 or 8 rows per
subgroup and 32 to 256 threads per workgroup, using GPU timestamps. Each shape gets 28 copies, like the
layers, so a small matrix can't stay in cache between repetitions. 8-bit results in GB/s (RESULTS.md
section 4; the full sweeps are in `results/raw/tune-<format>.json`):

| Matrix | Engine's setting (rows, threads) | At that setting | Best in the sweep | Best with 8 rows |
| --- | --- | --- | --- | --- |
| Q, K, V (4,096 × 1,024) | 2, 64 | 212 | 214 (2 rows, 256 threads) | 144 |
| Output projection (1,024 × 2,048) | 2, 64 | 187 | 205 (2, 32) | 107 |
| Gate + up (2 × 3,072 × 1,024) | 1 (2 rows read), 64 | 225 | 231 (1, 32) | 126 |
| Down (1,024 × 3,072) | 2, 64 | 196 | 213 (2, 256) | 122 |
| Output scores (151,936 × 1,024) | 4, 128 | 260 | 263 (2, 256) | 245 |

The row counts follow one rule: **each lane loads about 64 bytes of weights per step**, 128 for the huge
output matrix. `sgConfig` (`kernels.js:845`) encodes it: rows per subgroup = 64 ÷ chunk bytes (64 at 16
bits, 32 at 8, 16 at 4), halved for gate + up, never below 1. That gives 1, 2
and 4 rows for the per-layer matrices at 16, 8 and 4 bits; 1, 1 and 2 for gate + up; and 2, 4 and 4 for
the output scores (128 bytes, 128 threads per workgroup; at 4 bits the table is 8-bit). The rest use 64.

Fewer bytes per step and too few loads are in flight to cover the latency. More, and each thread needs
more registers, so fewer subgroups fit on a core (occupancy drops). At 8 and 4 bits the rule's row count
is the sweep's best for every per-layer matrix; at 16 bits it is within 3% of the best. The one clear miss
is a 4-bit output table, where 4 rows (241 GB/s) beat the rule's 8 (205), but the engine never uses one:
its 4-bit model keeps the table at 8 bits. Threads per workgroup matter less, and not consistently: the
best count changed from shape to shape and between runs, and the engine's 64 (128 for the output matrix)
came within 12% of the best in every case.

## 7. What is left: the cost of each dispatch

8-bit, 128 positions, per dispatch (the profile's job times in `results/reference.json` ÷ 28 layers):

| Matrix | Bytes | Time | GB/s | At 258 GB/s |
| --- | --- | --- | --- | --- |
| Q, K, V | 4,456,448 | 21.6 µs | 206 | 17.3 µs |
| Output projection | 2,228,224 | 11.2 µs | 199 | 8.6 µs |
| Gate + up | 6,684,672 | 28.6 µs | 234 | 25.9 µs |
| Down | 3,342,336 | 16.3 µs | 205 | 13.0 µs |
| Output scores | 165,306,368 | 642 µs | 258 | 641 µs |

Each small matrix takes 2.6 to 4.3 µs longer than streaming at the output matrix's 258 GB/s: a roughly fixed
cost per dispatch for starting workgroups, ramping up, and a tail where the last ones finish on an idle GPU.
Over 642 µs it vanishes; over 11 µs it is almost a quarter. Matrices are 87% of an 8-bit token (2.82 of the
3.22 ms the jobs add up to) and 92% of a 16-bit one (4.82 of 5.22 ms, from
`results/raw/before-one-job-attention/bench-bf16-profile.json`). Since attention went into one job
(lesson 12, section 8) they are 94% and 96%.

## 8. Unpacking a quantized chunk, briefly

A 32-weight group is 32 small integers plus one float16 scale (lesson 13). The helpers (`kernels.js:658`):

```
i8x4(u)   u32 = [w3 | w2 | w1 | w0], signed bytes, w0 lowest. Shift byte k to the top (u << 24, 16, 8, 0),
          reinterpret as i32, shift right 24: the byte, sign-extended.
i4lo(u)   u32 = 8 nibbles, weight k in bits 4k..4k+3, stored as value + 8: (u >> 0, 4, 8, 12) & 15 − 8
i4hi(u)   the same for nibbles 4..7: (u >> 16, 20, 24, 28) & 15 − 8
scale_at  two float16 scales per u32: unpack2x16float, then .x or .y by the group's parity
```

The integers go straight into `dot` with x; the scale multiplies each group's sum once, not each weight.

## 9. Read it, then rebuild it

The finished code: `matvecNaive` (`web/engine/kernels.js:91-109`). Copy `kernels.js` somewhere safe,
delete the body of its WGSL `main`, and write it again from section 3. From the project root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open <http://localhost:8765/web/test.html?format=bf16>: 16-bit weights are where `matvecNaive` runs. The
"naive, unfused" lines use it for every matrix, and must all be ✓. Then do the same for `matvecNaiveQ`
(`kernels.js:778-798`) with `?format=q8`. For more, rewrite the body of `matvecFast` after
`stageInput` (`kernels.js:151-170`); the "fast" setups at `?format=bf16` check it.

<details>
<summary>Hints (open only if you're stuck)</summary>

- The model dispatches ⌈N / 64⌉ workgroups of 64 (`model.js:332`): a thread with no row returns.
  `bf16lo(u)` is the weight at the even column, `bf16hi(u)` the odd one.
- For `matvecFast`: `lane = li % 64u`, row `n = wid.x * 4u + li / 64u`. Two `xs` entries per `W` load:
  `unpack8(w, 0u)` goes with `xs[2u * j]`, `unpack8(w, 1u)` with `xs[2u * j + 1u]`.
- Keep every `workgroupBarrier()` outside `if (n < N)`, and multiply the total by `inv`.

</details>

## 10. Check your understanding

1. Derive 633,233,408 bytes per token for the 8-bit model from the matrix shapes, then its ceiling on a
   273 GB/s GPU.
2. Draw which bytes lanes 0 to 3 read in one loop step of `matvecNaive` and of `matvecFast`. Why can
   the naive kernel still reach about 100 GB/s?
3. Interview: what limits the small per-layer matrices to 199–234 GB/s while the output matrix reaches
   258? What change would you try first?
4. Interview: `matvecSG` uses no workgroup memory and no barrier. What replaced each, and why must every
   lane run the same number of loop steps?
5. A 2-bit format would store a 32-weight chunk in 8 bytes. How many rows per subgroup does the 64-byte
   rule suggest, and what would you expect if you used 8 times that?

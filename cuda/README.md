# The decode kernel in CUDA

> **Run on a Tesla T4** (Google Colab's free runtime, CUDA 13.0, `sm_75`). The full output is in
> [`results/t4.txt`](results/t4.txt); every kernel passed its correctness check. It hasn't been run
> on a data-centre GPU yet.

`matvec_q8.cu` is the engine's fastest WebGPU kernel (`matvecSG` in `web/engine/kernels.js`)
ported to CUDA, with a benchmark over Qwen3-0.6B's matrix shapes and a correctness check. The
weight format is the engine's 8-bit one: int8 weights, one float16 scale per 32.

| Kernel | Idea | WebGPU counterpart |
| --- | --- | --- |
| `matvec_naive` | One thread per row. | the ladder's first rung |
| `matvec_warp<ROWS>` | One warp owns ROWS whole rows. Each lane loads 16 bytes at a time, keeps x in registers, and finishes each row with one `__shfl_xor_sync` reduction. No shared memory, no barriers. | `matvecSG`, with `subgroupAdd` |
| `matvec_dp4a<ROWS>` | The same, with x rounded to 8 bits per group of 32 first, so a group is eight `__dp4a` byte dot products. | none (WGSL has `dot4I8Packed`, not used yet) |

## Build and run

```sh
nvcc -O3 -arch=native -o matvec_q8 matvec_q8.cu
./matvec_q8                 # or: ./matvec_q8 --peak 3350   (GB/s, if the estimate is off)
```

It needs CUDA 11 or newer and a GPU with compute capability 6.1 or higher (for `__dp4a`). It uses
about 1 GB of GPU memory and runs in under a minute.

## What it prints

For each matrix shape (Q/K/V 4096 × 1024, output projection 1024 × 2048, gate + up 6144 × 1024,
down 1024 × 3072, output table 151,936 × 1024), it prints a line for each kernel, rows per warp and
threads per block, with:

- time per call;
- achieved bandwidth, and its share of the GPU's peak;
- relative error against a double-precision CPU answer: below 1e-5 for the float kernels, and
  reported (bound 2e-2) for `dp4a`, which rounds x.

Each per-layer shape gets 28 copies, cycled through, as the engine's 28 layers would be, so the L2
cache can't hold a matrix between calls and flatter the bandwidth. It ends with one token's worth
of matrix work, 28 layers plus the output table: the time, the tokens/s it implies, and the memory
limit.

## Results on a Tesla T4

The T4's peak is 320 GB/s, from its memory clock and bus width; the M4 Pro's is 273 GB/s. Each cell
is the best time over rows per warp and threads per block, with the rows it took. The M4 Pro column
is the WebGPU kernel's tuning sweep (`results/raw/tune-q8.json`), where the kernels also fuse a
norm, a residual add or SiLU.

| Matrix | Size | `warp`, T4 | `dp4a`, T4 | WebGPU, M4 Pro |
| --- | ---: | --- | --- | --- |
| q, k, v, 4096 × 1024 | 4.5 MB | 208 GB/s (65%), 4 rows | 214 GB/s (67%), 1 row | 214 GB/s (78%), 2 rows |
| output projection, 1024 × 2048 | 2.2 MB | 180 GB/s (56%), 4 rows | 181 GB/s (57%), 1 row | 205 GB/s (75%), 2 rows |
| gate + up, 6144 × 1024 | 6.7 MB | 225 GB/s (70%), 4 rows | 230 GB/s (72%), 1 row | 231 GB/s (85%), 2 rows¹ |
| down, 1024 × 3072 | 3.3 MB | 185 GB/s (58%), 4 rows | 204 GB/s (64%), 1 row | 213 GB/s (78%), 2 rows |
| output table, 151,936 × 1024 | 165 MB | 270 GB/s (84%), 4 rows | 284 GB/s (89%), 1 row | 263 GB/s (96%), 2 rows |

¹ The engine fuses gate and up, so one of its rows is a gate row and an up row: 2 weight rows.

The `dp4a` times include the small kernel that rounds x to 8 bits before every call. Its relative
error is 3.7–4.0 × 10⁻³, against at most 2.1 × 10⁻⁷ for the float kernels.

One token's matrices, 28 layers plus the output table, 633 MB:

| | Time | Tokens/s if nothing else took time | Share of the memory limit |
| --- | ---: | ---: | ---: |
| T4, `naive` | 27.49 ms | 36 | 7% |
| T4, `warp` | 2.91 ms | 344 | 68% |
| T4, `dp4a` | 2.80 ms | 357 | 71% |
| M4 Pro, WebGPU, in the engine's own profile | 2.82 ms | 355 | 82% |

The memory limit is 1.98 ms (505 tokens/s) on the T4 and 2.32 ms (431 tokens/s) on the M4 Pro.

## What it answers

1. **Does the same design reach a similar share of peak?** On the large output table, nearly:
   84–89% against the M4 Pro's 96%. On the per-layer matrices, no: 56–72% against 75–85%. The T4
   has 17% more bandwidth and reaches a smaller share of it, so one token's matrices take about
   the same time on both, 2.8–2.9 ms.
2. **Does the rule tuned on the M4 Pro hold?** No. On the M4 Pro, 2 rows per subgroup (64 bytes
   of weights per lane per step) is best for every shape, and 1 row is within 10% of it. On the
   T4, the same kernel is best at 4 rows (128 bytes) for every shape; 2 rows gives up 2–23% (the
   output table drops from 270 to 207 GB/s), and 1 row falls to about 35% of peak. A likely
   reason: each step also loads the group's 32 numbers of x as eight 16-byte loads (they hit the
   cache), against two 16-byte loads of weights and one scale per row. At 1 row, eight of a step's
   eleven loads are x. The `dp4a` kernel's x is 32 bytes, two loads, and it is at its best at 1
   row. So on the T4 the limit looks like load instructions per byte of weight. That is a reading
   of these numbers; a profile of the load pipeline in Nsight Compute would confirm it or not.
3. **How much of the small matrices' shortfall is launch and tail cost?** Most of it. The four
   per-layer times fit a straight line: about 4–4.6 µs per call, plus streaming at 262–264 GB/s,
   close to what the output table reaches. With 112 per-layer calls a token, that fixed part is
   about 0.5 ms of the T4's 2.9 ms. On a 3 TB/s GPU a 4.5 MB matrix streams in about 1.5 µs, so a
   fixed cost of that size would be most of every call. That still needs a run on an H100 or
   A100, which the free Colab runtime doesn't offer.

## What it changes for the engine

- The engine's rows per subgroup (`sgConfig` in `web/engine/kernels.js`) were tuned on one GPU. On
  an NVIDIA GPU, which Chrome's WebGPU also runs on, the same settings would cost 2–17% on the
  per-layer matrices, if WebGPU there behaves like CUDA. The tune page measures them; the engine
  could pick them per GPU.
- Rounding x to 8 bits was the fastest kernel on the T4, even with its extra launch. WGSL has
  `dot4I8Packed`, the same byte dot product, which the engine doesn't use yet.
- A persistent kernel per layer, already the plan for the M4 Pro, would recover a similar fixed
  cost here.

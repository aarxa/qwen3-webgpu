# The decode kernel in CUDA

> **Status: not yet run.** This was written on a Mac, which has no NVIDIA GPU. It type-checks
> cleanly (clang's CUDA front end, host and device side, `-Wall -Wextra`), but it has not been
> compiled with `nvcc` or run, so there are no CUDA numbers here yet.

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

## What to expect

Decode is memory-bound, so the number that matters is the share of peak bandwidth. On the M4 Pro
the WebGPU subgroup kernel reaches 199–234 GB/s on the per-layer matrices and about 260 GB/s on
the output table (73–95% of 273 GB/s). The questions this answers on an NVIDIA GPU:

1. Does the same design (a warp owns whole rows, 16-byte loads, no shared memory) reach a similar
   share of peak?
2. Does the rule tuned on the M4 Pro hold here? That rule: each lane should load about 64 bytes of
   weights per step, which means 2 rows per warp at 8 bits.
3. How much of the small matrices' shortfall is launch and tail cost? It should be larger on a GPU
   with 3 TB/s, where a 4.5 MB matrix takes only about 1.5 µs to stream.

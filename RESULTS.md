# Results

All numbers come from an Apple M4 Pro (16-core GPU, 273 GB/s peak memory bandwidth) in
Chrome 156, recorded with `web/bench.html` and `web/tune.html`, except section 8, which runs the
decode kernel's CUDA port on a Tesla T4, and section 9, recorded with `web/compare.html`. The raw
runs are in `results/raw/`, merged into `results/reference.json` by `tools/make_reference.py`.

**Method.**

- **Decode speed:** 128 new tokens after a 19-token chat prompt, with EOS ignored so every run is
  the same length. One warm-up run, then the median of 3. Tokens/s counts from the first new token
  to the last. The ladder in section 2 was recorded in one run per format when its sixth rung was
  added (10 December 2026). Its rungs use the 32-bit KV cache, which changes nothing at this short
  context (section 3). The sixth rung was recorded before the one-job kernel was rewritten to be
  safe on NVIDIA, which costs about 0.5% of a token here (section 3).
- **Time to first token:** from calling `generate` to the first token being chosen, for prompts of
  64, 256 and 1,024 tokens, with each prompt path. One warm-up run, then the median of 3.
- **Per-kernel times:** GPU timestamp queries around many repetitions of one job's dispatches, at a
  fixed context length. Sections 3 and 6 were recorded with the fifth rung, before the one-job
  attention, in separate runs (`bench.html?profile`) that also timed the prompts. They are kept in
  `results/raw/before-one-job-attention/`: `bench-<format>-profile.json`, and `bench-<format>.json`
  for the original ladder run. The one-job attention is measured against the fifth rung at the end
  of section 3, the two alternated in one page (`bench.html?ab`, saved as
  `results/raw/one-job-attention-<format>.json`). The explainer page shows the profiles from the
  current ladder runs, `results/raw/bench-<format>.json`.
- **Bandwidth:** "weight bandwidth" is the bytes of weights read per token × tokens/s. It ignores
  the KV cache and activations, which are small at short contexts.
- **Repeatability:** a second full 8-bit run (`results/raw/bench-q8-repeat.json`) landed within 1%
  on the fastest setup and within 6% on four of the other five rungs. The fused rung measured 216
  against 241 tokens/s: over a long session tokens/s drifts with the state of the machine, which is
  why the newest rung's gain is also measured by alternating it with the one before (section 3). The
  earlier five-rung ladder was run twice in full; its second set landed within 1% on the fastest
  setup and within 4% on every rung. GPU timestamps depend less on what else
  the machine is doing than tokens/s does, but not entirely: across runs, the whole 8-bit step at
  128 positions has measured between 3.35 and 3.71 ms. The tables use runs where the whole step and
  the sum of its parts agree to within 5% (10% at 4 bits, where the gap is consistent from run to
  run; see section 3). Tuning sweeps vary by a few percent between runs.

## 1. Headline

| Weights | Read per token | Tokens/s | Weight bandwidth | Same top token as 16-bit | KL divergence |
| --- | --- | --- | --- | --- | --- |
| 16-bit | 1,192 MB | 194 | 231 GB/s (85%) | 100% | 0 |
| 8-bit | 633 MB | 318 | 201 GB/s (74%) | 97.5% | 0.002 |
| 4-bit | 413 MB | 386 | 159 GB/s (58%) | 82.4% | 0.267 |

The bandwidth ceilings are 229 tokens/s for 16-bit, 431 for 8-bit and 661 for 4-bit. 16-bit gets
closest because its matrices are the biggest: each kernel spends longer streaming and
proportionally less time starting up and winding down (section 4).

A 256-token prompt is read in 111–116 ms in every format, 4–8× faster than one position at a time
(section 6).

On the same Mac and the same test, this engine decodes 2.3× as fast as WebLLM at 16 bits and 3.6×
at 4 bits (section 9).

## 2. One speed-up at a time

Each rung adds one idea to the one above. Every rung produces the same tokens; `web/test.html`
checks that for every setup. Each cell is tokens/s, with weight bandwidth in brackets.

| Setup | 16-bit | 8-bit | 4-bit | Dispatches per token |
| --- | --- | --- | --- | --- |
| One thread per row; CPU waits for each token | 82 (98 GB/s) | 120 (76 GB/s) | 141 (58 GB/s) | 511 |
| + keep the loop on the GPU, 12 tokens queued | 91 (108 GB/s) | 151 (96 GB/s) | 170 (70 GB/s) | 511 |
| + workgroup matrix kernel | 141 (168 GB/s) | 183 (116 GB/s) | 208 (86 GB/s) | 511 |
| + fused kernels, split-context attention | 172 (205 GB/s) | 241 (153 GB/s) | 273 (113 GB/s) | 202 |
| + subgroup matrix kernel | 185 (220 GB/s) | 294 (186 GB/s) | 351 (145 GB/s) | 202 |
| + attention in one job while the conversation is short | 194 (231 GB/s) | 318 (201 GB/s) | 386 (159 GB/s) | 146 |
| Best kernels, no KV cache | 7.2 | 11.5 | 14.3 | 146 per position |

From the first rung to the last: 2.37× (16-bit), 2.65× (8-bit), 2.74× (4-bit). The 8-bit first rung
measured 127 tokens/s in the repeat run, which would make it 2.50×.

What each rung changes:

- **One thread per row.** Each thread computes one output of a matrix × vector product by itself.
  Its loads are strided across rows, so neighbouring threads never read neighbouring memory.
- **Keep the loop on the GPU.** The position counter, the attention dispatch size and the chosen
  token all live in GPU buffers. An `advance` kernel moves to the next position, and
  `dispatchWorkgroupsIndirect` sizes attention from a GPU-written buffer. The CPU queues 3 batches
  of 4 tokens and only reads back token ids, so the GPU never waits on JavaScript.
- **Workgroup matrix kernel.** 32 to 64 threads share a row and make 16-byte loads. The input
  vector is staged in workgroup memory, and a shared-memory tree sums each row.
- **Fused kernels.** Several small kernels fold into their neighbours:
  - RMSNorm folds into the following matrix kernel: scale by `1/rms` at the end.
  - Residual adds fold into the output-projection and down-projection kernels.
  - SiLU(gate) × up folds into the gate/up kernel.
  - Per-head norm, RoPE and the KV-cache write become one kernel.

  Attention becomes two kernels split along the context, instead of three kernels with one
  workgroup per head.
- **Subgroup matrix kernel.** A 32-lane subgroup owns a few whole rows. Each lane holds its slice
  of x in registers and takes chunks i, i+32, … of every row. One `subgroupAdd` per row finishes
  it, with no shared memory and no barriers, and each thread has several 16-byte loads in flight.
  The fused RMSNorm's sum of squares is one more `subgroupAdd`.
- **Attention in one job.** Under 1,024 positions, one workgroup per query head does the per-head
  norm, RoPE, the cache write, the scores, one softmax and the weighted sum of V: one dispatch per
  layer instead of three. A 32-lane subgroup holds a whole 128-number head, so a head's norm is one
  `subgroupAdd` and RoPE's partner half is one `subgroupShuffleXor`; the kernel has four barriers.
  Past 1,024 positions the split attention takes over. Lesson 12, section 8.

Without a KV cache, every new token reruns the whole sequence. That is 28× slower here even with
the best kernels, and the gap grows with every token.

## 3. Where the time goes

8-bit weights, one token, with the fastest settings before the one-job attention (the fifth rung,
`results/raw/before-one-job-attention/bench-q8-profile.json`). The end of this section measures what
the sixth rung changes. The GB/s column is bytes read divided by time; for attention the bytes are the
KV cache: 229 MB at 2,000 positions in 16 bits, 459 MB in 32.

| Job | Dispatches | 128, 16-bit cache | GB/s | 2,000, 16-bit cache | GB/s | 2,000, 32-bit cache | GB/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Embedding lookup | 1 | 0.002 ms | | 0.001 ms | | 0.002 ms | |
| Q, K, V projections | 28 | 0.604 ms | 206 | 0.570 ms | 219 | 0.587 ms | 212 |
| Q/K norm, RoPE, cache write | 28 | 0.085 ms | | 0.085 ms | | 0.080 ms | |
| Attention | 56 | 0.301 ms | 49 | 1.428 ms | 161 | 2.381 ms | 193 |
| Attention output projection | 28 | 0.313 ms | 199 | 0.310 ms | 201 | 0.310 ms | 201 |
| MLP gate and up | 28 | 0.800 ms | 234 | 0.796 ms | 235 | 0.806 ms | 232 |
| MLP down | 28 | 0.458 ms | 205 | 0.473 ms | 198 | 0.447 ms | 210 |
| Output scores (151,936 rows) | 1 | 0.642 ms | 258 | 0.635 ms | 260 | 0.633 ms | 261 |
| Pick next token | 3 | 0.016 ms | | 0.016 ms | | 0.016 ms | |
| Next position | 1 | 0.001 ms | | 0.001 ms | | 0.001 ms | |
| **Whole token** | 202 | **3.38 ms** | | **4.33 ms** | | **5.35 ms** | |

The jobs timed separately add up to 3.22, 4.32 and 5.26 ms. The rest is the GPU switching between
kernels. At 128 positions the whole step, 3.38 ms, is 296 tokens/s of GPU time, against 292
measured end to end.

What this says:

- **Matrix × vector is 87% of a token at short contexts** (2.82 of the 3.22 ms of parts), and the
  big output matrix runs at 94% of peak bandwidth. The small per-layer matrices (2–7 MB each)
  reach 199–234 GB/s. Each dispatch pays a few microseconds of ramp-up and tail: for example, the
  4.5 MB Q/K/V matrix takes 21.6 µs where streaming at the output matrix's 258 GB/s would take
  17.3 µs.
- **Attention is small at 128 positions but the biggest job at 2,000.** With a 32-bit cache it
  reads 459 MB per token at 193 GB/s, which is already bandwidth-bound, so the fix is fewer bytes,
  not a faster kernel.
- **A 16-bit cache cuts attention at 2,000 positions from 2.38 to 1.43 ms,** and the whole token
  from 5.35 to 4.33 ms: 187 → 231 tokens/s at that length. Halving the bytes didn't halve the
  time, because part of attention's cost is fixed. At 128 positions it takes 0.30 ms while reading
  only 15 MB. Without that part, the time that grows with context went from 2.08 to 1.13 ms, 1.84×.
- **Before the split-context rewrite, attention took 1.41 ms at 128 positions.** It used one
  workgroup per head walking every position, plus a separate softmax pass. The two-pass chunked
  version takes 0.37 ms with the same 32-bit cache (the original ladder run in
  `results/raw/before-one-job-attention/bench-q8.json`) and 0.30 ms with a 16-bit one.

The same comparison for every format, at 2,000 positions:

| Weights | Attention, 32-bit cache | Attention, 16-bit cache | Token, 32-bit cache | Token, 16-bit cache |
| --- | --- | --- | --- | --- |
| 16-bit | 2.37 ms | 1.39 ms | 7.46 ms | 6.36 ms |
| 8-bit | 2.38 ms | 1.43 ms | 5.35 ms | 4.33 ms |
| 4-bit | 2.38 ms | 1.40 ms | 4.95 ms | 4.01 ms |

Attention doesn't depend on the weight format, so it takes the same time in all three. At 4 bits
the whole step runs 7–10% longer than its parts, in every run so far. Its kernels are shorter, so
the switches between them weigh more.

### Attention in one job

Below 1,024 positions the sixth rung replaces each layer's q/k norm dispatch and both attention
dispatches with one (lesson 12, section 8): 146 dispatches per token instead of 202. Here it is
alternated with the fifth rung in one page, 9 runs of each, and then both are profiled back to back
with the 16-bit cache, 5 times each (`web/bench.html?ab`, saved as
`results/raw/one-job-attention-<format>.json`; medians):

| Weights | Tokens/s, fifth rung → sixth | Attention and q/k norm, 128 positions | Whole token, 128 positions |
| --- | --- | --- | --- |
| 16-bit | 185 → 192 (+4.2%) | 0.42 → 0.21 ms | 5.39 → 5.14 ms |
| 8-bit | 293 → 317 (+8.2%) | 0.42 → 0.21 ms | 3.49 → 3.17 ms |
| 4-bit | 356 → 388 (+9.1%) | 0.43 → 0.21 ms | 2.87 → 2.60 ms |

The gains are the point here, since both settings ran in the same minutes; absolute numbers drift by
a few percent between sessions. Across the context, at 8 bits (attention and the q/k norm, per token):

| Positions | 64 | 128 | 256 | 512 | 768 | 1,023 |
| --- | --- | --- | --- | --- | --- | --- |
| Three dispatches per layer | 0.39 ms | 0.42 ms | 0.49 ms | 0.66 ms | 0.78 ms | 0.96 ms |
| One dispatch per layer | 0.17 ms | 0.21 ms | 0.28 ms | 0.46 ms | 0.58 ms | 0.74 ms |

- **The saving is fixed: 0.20 to 0.22 ms per token at every length,** about the start-up cost of
  the 56 dispatches that went, 4 µs each. The time that grows with the context grows at the same
  rate in both (about 0.6 µs per position), since both read the same cache.
- **The whole token gains a little more than attention does at 128 positions** (0.25–0.32 ms
  against 0.21–0.22): 56 fewer dispatches is also 56 fewer switches between kernels. Across the
  lengths, the whole-token difference is noisier (0.13–0.36 ms at 8 bits) than the attention one.
- **The gain is largest at 8 and 4 bits** because the same 0.25–0.32 ms is a bigger share of a
  shorter token: 8–9% of an 8- or 4-bit token, 4–5% of a 16-bit one.
- **These runs use the final kernel,** written so that no lane branches off before a subgroup
  operation, for NVIDIA's sake (lesson 12, section 8). Timed against the first version, alternately
  in one page, that costs 0.6 µs per layer at 128 positions (6.6 → 7.2 µs, 16-bit cache), about 0.5%
  of a token. A run of the first version measured +11%, +11% and +5%; the rest of the difference
  is drift between sessions.

## 4. Tuning the subgroup kernel

`web/tune.html` times the subgroup kernel for every matrix shape, with 1, 2, 4 or 8 rows per
subgroup and 32 to 256 threads per workgroup. Each shape gets 28 separate copies, like the 28
layers, so the GPU's caches can't hold a small matrix between repetitions and flatter it. The
sweeps are in `results/raw/tune-<format>.json`.

8-bit, in GB/s:

| Matrix | Engine's setting (rows, threads) | At that setting | Best in the sweep | Best with 8 rows |
| --- | --- | --- | --- | --- |
| Q, K, V (4,096 × 1,024) | 2, 64 | 212 | 214 (2 rows, 256 threads) | 144 |
| Output projection (1,024 × 2,048) | 2, 64 | 187 | 205 (2, 32) | 107 |
| Gate + up (2 × 3,072 × 1,024) | 1 (2 rows read), 64 | 225 | 231 (1, 32) | 126 |
| Down (1,024 × 3,072) | 2, 64 | 196 | 213 (2, 256) | 122 |
| Output scores (151,936 × 1,024) | 4, 128 | 260 | 263 (2, 256) | 245 |

The engine picks the row count with one rule: each lane should load about 64 bytes of weights per
step (128 for the huge output matrix). Below that, too few loads are in flight to cover memory
latency; above it, register pressure cuts occupancy. At 8 and 4 bits the rule's row count is the
best row count for every per-layer matrix. At 16 bits it is within 3% of the best. The one clear
miss is a 4-bit output table, where 4 rows (241 GB/s) beat the rule's 8 (205), but the engine
doesn't use one: its 4-bit model keeps the output table in 8 bits.

Threads per workgroup mattered less, and not consistently: the best count changed from shape to
shape and between runs. The engine uses 64, or 128 for the output matrix, which came within 12%
of the best in every case. `sgConfig()` in `kernels.js` encodes both choices.

## 5. Quantization quality

`tools/quant_eval.py` compares each format with the 16-bit model at every one of the 199 prompt
positions of four test prompts. It also counts how many greedy tokens match before the first
difference, out of 40 per prompt (7 and 14 for the two short prompts).

| Format | Bits per weight | Same top token | KL divergence | Greedy tokens matching |
| --- | --- | --- | --- | --- |
| 8-bit, searched scales | 8.5 | 97.5% | 0.002 | 7/7, 14/14, 40/40, 40/40 |
| 4-bit, searched scales, 8-bit output table (shipped) | 4.5 | 82.4% | 0.267 | 7/7, 1/14, 40/40, 4/40 |
| 4-bit, plain rounding | 4.5 | 76.4% | 0.290 | 7/7, 1/14, 3/40, 4/40 |
| 4-bit, 4-bit output table too | 4.5 | 79.9% | 0.291 | 7/7, 1/14, 40/40, 7/40 |

The per-group scale search tries 17 multiples (0.75 to 1.15) of the plain "largest weight maps to
the end of the range" scale and keeps the one with the least squared error. It is worth 6 points of
top-1 agreement at 4 bits. Even so, 4 bits is a real quality loss on a model this small, so 8-bit
is the default.

## 6. Reading the prompt

Decode reads every weight once per token. A prompt doesn't have to: its positions are all known up
front, so they go through the model in batches of up to 256, and matrix × vector becomes matrix ×
matrix. Time to first token, one position at a time → batched:

| Prompt | 16-bit weights | 8-bit | 4-bit |
| --- | --- | --- | --- |
| 64 tokens | 248 → 34 ms (7.2×) | 157 → 33 ms (4.7×) | 124 → 33 ms (3.8×) |
| 256 tokens | 974 → 116 ms (8.4×) | 620 → 111 ms (5.6×) | 465 → 112 ms (4.1×) |
| 1,024 tokens | 4,070 → 524 ms (7.8×) | 2,595 → 506 ms (5.1×) | 2,041 → 512 ms (4.0×) |

One position at a time is memory-bound, so it scales with the bytes of weights. Batched, the time
barely depends on the format. The weights are decoded to 32-bit floats on their way into workgroup
memory, so the arithmetic is the same in every format, and the arithmetic is now the limit. That
is why the speed-up is largest for 16-bit weights.

These are from the 10 December run (`results/reference.json`), after the one-job attention made
one position at a time faster. The first run, before it, had 695 → 110 ms at 8 bits for 256 tokens.

How the prompt goes through:

- **`matmul`** tiles the output into 64 positions × 64 outputs per workgroup. Each step, 256
  threads copy a 64 × 32 slice of the input and of the weights into workgroup memory, decoding the
  weights on the way. Each thread then accumulates a 4 × 4 block of outputs, strided 16 apart so
  that neighbouring threads read neighbouring words. RMSNorm runs as its own small kernel here, and
  the residual add folds into the output and down projections.
- **`attnPrefill`** gives each (position, KV head) a 32-lane subgroup. It walks the causal range
  with an online softmax and writes the two query heads that share the KV head.
- **The KV cache** is written for every position in the batch, by the same per-head norm and RoPE
  code as decode. After the last batch, one head-only step picks the first token.
- **Batch state.** Each batch's first position and length go in a small buffer, written with
  `queue.writeBuffer` before that batch's submit. Queue order makes this safe without waiting.

One batch of 256 positions, 8-bit weights, 108.6 ms and 254 dispatches:

| Job | Dispatches | Time | TFLOPS |
| --- | --- | --- | --- |
| RMSNorm | 56 | 0.58 ms | |
| Q, K, V projections | 28 | 26.17 ms | 2.30 |
| Q/K norm, RoPE, cache write | 28 | 1.81 ms | |
| Attention (causal) | 28 | 5.67 ms | |
| Attention output projection | 28 | 14.01 ms | 2.15 |
| MLP gate and up (and SiLU × up) | 56 | 39.45 ms | 2.29 |
| MLP down | 28 | 20.40 ms | 2.21 |
| Embedding lookup, copy last row | 2 | 0.005 ms | |

Matrix work is 225 GFLOP per batch, and matrix × matrix is 92% of the time, at 2.25 TFLOPS
overall. (The gate and up time includes the small SiLU kernel, which the TFLOPS figure doesn't
count, so that row reads slightly low.) Memory isn't the limit: each weight is read once per
64-position tile, 1.87 GB per batch, about 19 GB/s. Nor is arithmetic: `web/gpucheck.html?peak`
measures this GPU's 32-bit multiply-add throughput at 6.0 TFLOPS
(`results/raw/gpucheck-peak.json`), so the kernel reaches 37% of
it. The likely limit is workgroup memory: each thread loads 8 values from it for every 16
multiply-adds.

## 7. Next steps, with expected gains

These are estimates, not measurements.

- **A faster prompt kernel.** Bigger register tiles (8 × 8 outputs per thread instead of 4 × 4)
  double the multiply-adds per workgroup-memory load. Subgroup matrix operations would hand
  the tile to the hardware's matrix units, but they aren't among the features this Chrome offers
  yet. Either
  could move the kernel from 2.25 TFLOPS toward the GPU's 6.0; the first is a contained change
  to `matmul`.
- **Fewer, bigger dispatches.** Running Q/K/V and the gate/up/down matrices of a layer in one
  persistent kernel would recover part of the start-up and tail cost on each small matrix. If
  every matrix streamed at the 258 GB/s the output matrix already reaches, an 8-bit token would
  take about 0.44 ms less: about 2.6 ms with the one-job attention, roughly 380 tokens/s.
- **The q/k norm inside the split attention.** Past 1,024 positions the q/k norm, RoPE and cache
  write are still their own dispatch, 0.09 ms per token at 2,000 positions. Folding them into
  `attnPartial` would take out 28 dispatches there: 2–3% at that length.
- **Speculative decoding.** A smaller draft proposes several tokens and Qwen3-0.6B verifies them in
  one batched pass. The prompt kernels make the verification pass possible; it needs a tile shape
  suited to a handful of positions rather than 64.
- **A data-centre GPU.** On the T4 (section 8) each small matrix carries about 4 µs of fixed cost.
  An H100 streams a 4.5 MB matrix in about 1.5 µs, so if the fixed cost stays near 4 µs it would
  be most of every per-layer matrix there, and a persistent kernel would matter more than it does
  here. The CUDA benchmark would measure it.

Two earlier estimates can now be checked. The 16-bit cache was expected to take a token at 2,000
positions from 5.44 to about 4.3 ms; it measured 4.33 ms (against 5.35 ms for the 32-bit cache in
the same run). Batched prefill was expected to bring a 500-token prompt from about 1.7 s to well
under 0.3 s; 256 tokens now take 0.11 s and 1,024 take 0.51 s.

## 8. The decode kernel on an NVIDIA GPU

`cuda/matvec_q8.cu` is the subgroup kernel ported to CUDA, plus a version that rounds x to 8 bits
and uses `__dp4a` byte dot products. It was run on a Tesla T4 (Google Colab, CUDA 13.0, 320 GB/s
peak memory bandwidth). The raw output is in `cuda/results/t4.txt`; the full tables are in
`cuda/README.md`. Each cell is the best over rows per warp and threads per block, with its share of
that GPU's peak.

| Matrix | T4, same kernel | T4, `dp4a` | M4 Pro, WebGPU (section 4) |
| --- | ---: | ---: | ---: |
| q, k, v | 208 GB/s (65%) | 214 GB/s (67%) | 214 GB/s (78%) |
| output projection | 180 GB/s (56%) | 181 GB/s (57%) | 205 GB/s (75%) |
| gate + up | 225 GB/s (70%) | 230 GB/s (72%) | 231 GB/s (85%) |
| down | 185 GB/s (58%) | 204 GB/s (64%) | 213 GB/s (78%) |
| output table | 270 GB/s (84%) | 284 GB/s (89%) | 263 GB/s (96%) |
| one token's matrices | 2.91 ms (68%) | 2.80 ms (71%) | 2.82 ms (82%, section 3) |

- **Share of peak.** Lower on the T4 for the per-layer matrices. But the T4 has 17% more
  bandwidth, so one token's matrices take about the same time on both.
- **Rows per warp.** The T4 is best at 4 for every shape, against 2 on the M4 Pro (section 4). At
  2 rows it gives up 2–23%; at 1 row it falls to about 35% of peak. Each step loads the group's 32
  numbers of x as eight 16-byte loads, beside two weight loads and a scale per row. The `dp4a`
  kernel, whose x is a quarter of the size, is best at 1 row. So the T4 seems limited by load
  instructions per byte of weight. That is not yet confirmed with a profiler.
- **Fixed cost.** The four per-layer times fit a straight line: about 4–4.6 µs per call, plus
  262–264 GB/s, close to the output table's rate. So the small matrices' shortfall is mostly a
  fixed cost per call, about 0.5 ms of a token's 2.9 ms.

## 9. Next to WebLLM

`web/compare.html` runs this engine and WebLLM 0.2.89 in one page, on the same GPU and in the same
browser. Both get the same prompt text, 19 tokens in chat form with thinking off; WebLLM takes it
through its plain completions API, since its chat API adds a system prompt. Both decode greedily,
ignore the end-of-answer token and make 128 new tokens. One timer serves both: the page notes when
each new token arrives, and tokens/s is (tokens − 1) ÷ (last arrival − first arrival). After a
warm-up of each engine, runs alternate between the two; the tables give medians of 7. WebLLM's own
readout lands within 1% of this timer. This engine runs its fastest settings with the 16-bit cache,
as the demo does, so its numbers sit a little above the ladder's (section 2, 32-bit cache). WebLLM offers Qwen3-0.6B at 16 and 4 bits but not 8, so
there are two pairs.

| Weights | Read per token | Tokens/s | Range | Weight bandwidth | First token |
| --- | --- | ---: | --- | ---: | --- |
| This engine, 16-bit (bfloat16) | 1,192 MB | **198** | 194–201 | 236 GB/s | 49–51 ms |
| WebLLM, `q0f16` | 1,192 MB | 88 | 84–89 | 104 GB/s | 26–27 ms |
| This engine, 4-bit (8-bit output table) | 413 MB | **401** | 396–408 | 166 GB/s | 31–45 ms |
| WebLLM, `q4f16_1` | 335 MB | 113 | 111–117 | 38 GB/s | 23–32 ms |

That is 2.3× at 16 bits and 3.6× at 4 bits. An earlier run, before the one-job attention
(section 3) and with the engine's 202 dispatches per token, gave 2.1× and 3.2×. At 16 bits the two
engines read the same bytes per token, so the format isn't the difference. WebLLM's 4-bit model is
the smaller of the two, which would favour it. WebLLM does reach the first token sooner on this
short prompt; longer prompts weren't compared.

The answers are a check that both ran the model properly. This engine's 16-bit answer matches
Hugging Face's greedy answer word for word ("GPU — Power of the cloud, Speed in the data."). WebLLM's
16-bit answer parts after "GPU —" ("GPU — power, in code, it shines."), which fits a model run in
float16 rather than bfloat16.

**Where WebLLM's time goes.** `compare.html?trace` wraps the WebGPU calls and counts them over one
run of each engine. Wrapping costs a little, so these runs aren't used for speed.

| Per token | This engine | WebLLM |
| --- | ---: | ---: |
| GPU jobs (dispatches) | 147 | 476 |
| Compute passes | 0.27 (one per 4 tokens) | 476 (one per job) |
| Submissions | 0.27 | 8 |
| `writeBuffer` uploads | 0.05 | 491 |
| Waits for the GPU | 0.26 (12 tokens queued ahead) | 1 |
| Bytes read back | 4 | 4 |

Both pick the next token on the GPU and read back only its id. Against reading the weights at the
M4 Pro's full 273 GB/s, a WebLLM token takes 7.1 ms longer at 16 bits and 7.6 ms longer at 4 bits;
a token here takes 0.7 and 1.0 ms longer. Two of WebLLM's differences can be tried on this engine
by forcing it into the same shape (traced runs, ms per token at 4 / 16 bits):

| This engine | ms per token |
| --- | --- |
| As it is | 2.50 / 5.13 |
| One compute pass per GPU job, as WebLLM | 2.43 / 5.16 |
| Waiting for every token before sending the next, as WebLLM | 3.04 / 5.65 |

- **Compute passes cost nothing measurable.** 146 extra passes per token change nothing.
- **Waiting for every token costs about 0.5 ms** (0.54 at 4 bits, 0.52 at 16). That explains
  about half a millisecond of WebLLM's 7.
- **The rest is GPU time.** Between two of WebLLM's tokens, the page takes 1.4 ms (4-bit) and
  1.5 ms (16-bit) to send the next token's 8 submissions, and the GPU then keeps working another
  7.3 and 9.9 ms. Reading 3.5× fewer bytes at 4 bits saves only 2.6 ms of that, about what full
  bandwidth would save (3.1 ms), so most of the GPU time is something other than reading weights.
  Candidates are a fixed cost on each of its 476 jobs (section 8 measures about 4 µs a call for
  this engine's kernel on a T4) and kernels that use the bandwidth less well. WebLLM's kernels
  weren't timed one by one, so this stays open.

Limits: one Mac, one browser, one WebLLM version and a short context (19 + 128 positions). The raw
runs and traces are in `results/raw/webllm-compare.json`.

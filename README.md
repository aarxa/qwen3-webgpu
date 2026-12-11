# Qwen3 in a browser tab, from scratch

[![The demo page writing a story while each optimization is switched off in turn: 313, 288, 239, 144, 118, then 102 tokens a second](web/demo.gif)](https://aarxa.github.io/qwen3-webgpu/)

*The demo on an Apple M4 Pro, with each optimization switched off in turn. These answers are 512 tokens long, so the
speeds sit a little under the 128-token figures below.*

**Try it: <https://aarxa.github.io/qwen3-webgpu/>.** It needs a browser with WebGPU, such as a
recent Chrome or Edge on a desktop. The 8-bit weights are a 633 MB download from Hugging Face,
kept by the browser after the first visit.

An LLM inference engine written from scratch in WebGPU. It runs
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on the GPU from inside a browser tab, at
**318 tokens/s with 8-bit weights on an Apple M4 Pro**, and 345 on an NVIDIA RTX 3070 Ti Laptop
GPU. On the same Mac, in one page and on one test, it decodes 2.3× as fast as
[WebLLM](https://github.com/mlc-ai/web-llm) at 16 bits and 3.6× at 4 bits ([below](#next-to-webllm)).

Every piece is hand-written: the safetensors parser, the 33 compute shaders, the BPE tokenizer, the
8- and 4-bit quantizer and the sampler. There are no ML libraries and no runtime: about 3,300 lines
of JavaScript and WGSL in `web/engine/`. A NumPy reference model came first. It is checked
against Hugging Face transformers, and the GPU engine is checked against both at every layer.

`web/index.html` is an interactive explainer. Load the model and chat with it. Flip each
optimization on and off while it generates and watch tokens/s move. Profile where each token's time
goes on your own GPU, and see which earlier tokens each token attended to.

## Results

Apple M4 Pro (273 GB/s memory bandwidth), Chrome 156. Each run decodes 128 new tokens after a
19-token prompt; figures are the median of 3 runs.

| Weights | Read per token | Tokens/s | Weight bandwidth | Same top token as 16-bit |
| --- | --- | --- | --- | --- |
| 16-bit (original) | 1.19 GB | **194** | 231 GB/s (85% of peak) | 100% |
| 8-bit | 633 MB | **318** | 201 GB/s (74%) | 97.5% |
| 4-bit (8-bit output table) | 413 MB | **386** | 159 GB/s (58%) | 82.4% |

On an NVIDIA RTX 3070 Ti Laptop GPU (Chrome 158, Windows 11, Direct3D 12), with its own kernel
settings: **345** tokens/s at 8 bits (218 GB/s) and **359** at 4
([results/nvidia-rtx-3070-ti.md](results/nvidia-rtx-3070-ti.md)).

Decoding one token means reading every weight once, so speed is set by memory bandwidth.
"Weight bandwidth" is bytes read per token × tokens/s. A 256-token prompt reaches its first token
in 110 ms at 8 bits, against 695 ms one position at a time. The step-by-step speed-ups are below. The
full write-up, with per-kernel timings, the kernel tuning sweep, the prompt kernel and what limits
speed now, is in [RESULTS.md](RESULTS.md).

| Each rung adds one idea (8-bit) | Tokens/s |
| --- | --- |
| One thread per output row; CPU waits for each token | 120 |
| + keep the decode loop on the GPU, 12 tokens queued ahead | 151 |
| + workgroup matrix kernel (shared-memory input, tree reduction) | 183 |
| + fused kernels (norms, residuals, SiLU, RoPE) and split-context attention | 241 |
| + subgroup matrix kernel (`subgroupAdd`, no barriers, rows per lane autotuned) | 294 |
| + attention in one job while the conversation is short (3 dispatches per layer → 1) | 318 |
| Best kernels without a KV cache, for comparison | 11.5 |

The last rung on its own, alternated with the one before it in one page: +8% at 8 bits, +9% at 4,
+4% at 16 ([RESULTS.md](RESULTS.md#attention-in-one-job)).

### Next to WebLLM

[`web/compare.html`](web/compare.html) runs this engine and WebLLM 0.2.89 in one page on the same
Mac: the same 19-token prompt, greedy decoding, 128 new tokens with the end-of-answer token
ignored, and one timer for both. Runs alternate between the two engines; medians of 7.

| Weights | This engine | WebLLM | |
| --- | --- | --- | --- |
| 16-bit (both read 1,192 MB per token) | **198** tokens/s | 88 (`q0f16`) | 2.3× |
| 4-bit (413 MB per token here, 335 MB in WebLLM) | **401** tokens/s | 113 (`q4f16_1`) | 3.6× |

At 16 bits both engines read the same bytes per token, so the gap isn't the weight format: this
engine streams weights at 236 GB/s, WebLLM at 104. A trace of WebGPU calls finds 476 GPU jobs per
token in WebLLM against 147 here, and a wait for the GPU after every token where this engine
queues 12 ahead. Forcing this engine to wait for every token costs it about 0.5 ms per token;
giving each job its own compute pass, as WebLLM does, costs it nothing. The rest is GPU time:
WebLLM's GPU is still working 7–10 ms after the page sends a token's last job. WebLLM's kernels weren't
timed one by one, so which of them take the time is open. WebLLM does reach the first token sooner
on this short prompt (23–32 ms against 31–51 ms). Details are in
[RESULTS.md, section 9](RESULTS.md#9-next-to-webllm); the runs and traces are in
`results/raw/webllm-compare.json`.

## Run it

You need a browser with WebGPU (recent Chrome or Edge on macOS, Windows or ChromeOS) and Python 3
with NumPy.

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

```bash
python3 tools/export_quant.py
```

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Then open <http://localhost:8765/web/>. `export_quant.py` writes the 8-bit and 4-bit model folders
next to the original, plus answer keys for testing them.

Other pages:

- `web/test.html?format=q8`: every layer, the scores and the greedy tokens, for every kernel setup,
  checked against the answer keys (`bf16`, `q8`, `q4`).
- `web/bench.html?format=q8`: the speed-up ladder and per-kernel profiles. Add `&ab` to alternate
  the last two rungs instead, for a tighter measure of the newest one.
- `web/tune.html?format=q8`: the rows-per-subgroup sweep for each matrix shape.

These pages also run on the published site, with the weights from Hugging Face, so testing another
machine needs only a browser:
<https://aarxa.github.io/qwen3-webgpu/web/test.html?format=q8>.

To host the demo, put the `Qwen3-0.6B-q8` and `-q4` folders, plus `config.json` and `tokenizer.json`
in `Qwen3-0.6B`, somewhere that serves them with CORS (a Hugging Face model repo works). Then open
the page with `?models=<that url>`.

## How it works

- **Loading.** `weights.js` parses safetensors by hand and streams each tensor from the network
  straight into a mapped GPU buffer, never holding the 1.5 GB file in memory. Q, K and V are packed
  into one matrix and gate and up into another, so one kernel reads each. The download is split in
  two with `ReadableStream.tee()`: one copy goes to the GPU, the other into the browser's Cache
  Storage, so the next visit loads from disk. An interrupted download is never stored.
- **One token is a fixed list of 146 dispatches** (202 past 1,024 positions). The position
  counter, the attention dispatch size (via `dispatchWorkgroupsIndirect`) and the chosen token all
  live on the GPU. The CPU queues 12 tokens ahead and only ever reads back token ids.
- **Matrix × vector is most of the time** (92–96% at short contexts). There are three kernels, from one thread per row to a
  subgroup kernel where 32 lanes own whole rows: input in registers, one `subgroupAdd` per row, no
  shared memory, no barriers. The number of rows per subgroup was tuned per shape: the sweet spot
  is each lane loading about 64 bytes of weights per step on the M4 Pro, whatever the format, and
  far more on NVIDIA GPUs (below).
- **Fusion.** RMSNorm is folded into the next matrix kernel: the 32 lanes see all of x, so the sum
  of squares is one more `subgroupAdd`. Residual adds, SiLU × up, per-head norm, RoPE and the KV
  cache write are folded in too.
- **Attention in one job while the conversation is short.** Below 1,024 positions one workgroup per
  query head does the per-head norm, RoPE, the cache write, the scores, one softmax and the
  weighted sum of V, so a layer's attention is one dispatch instead of three. A 32-lane subgroup
  holds a whole head: its norm is one `subgroupAdd`, RoPE's partner half one `subgroupShuffleXor`,
  and the kernel needs only four barriers. That saves a fixed 0.2–0.26 ms per token.
- **Attention split along the context, past that.** Each (KV head, 32-position chunk) pair gets its
  own workgroup: scores, a softmax within the chunk, and a weighted sum of V. A second kernel merges
  the chunks by rescaling with each chunk's max. This is the flash-decoding idea, and it spreads a
  long conversation over every core.
- **A 16-bit KV cache.** Keys and values are stored as float16, two per 32-bit word
  (`pack2x16float`), so attention reads half the bytes: 229 MB per token at 2,000 positions instead
  of 459 MB. At that length an 8-bit token takes 4.33 ms instead of 5.35.
- **The prompt in batches.** Decode reads every weight once per token. The prompt goes through up to
  256 positions at a time instead, with matrix × matrix kernels: each workgroup computes a 64 × 64
  tile of outputs from slices of the input and the weights staged in workgroup memory, so each
  weight read from memory is used for 64 positions. Prompt attention is causal, one subgroup per
  (position, KV head), with an online softmax.
- **Sampling on the GPU.** Greedy, or temperature + min-p, using the Gumbel-max trick: add noise to
  the scaled scores and take the argmax, with no softmax over 151,936 entries.
- **Quantization.** Symmetric, groups of 32 weights, one float16 scale per group. Each group's scale
  is chosen from 17 candidates to minimise rounding error. In the 4-bit format the shared
  embedding/output table stays at 8 bits.
- **Tokenizer.** Byte-level BPE with Qwen's pre-tokenizer regex, NFC normalization and the chat
  template. It matches Hugging Face `tokenizers` on 5,429 test cases and on every Unicode code point.

## How it was checked

| What | Against | Result |
| --- | --- | --- |
| NumPy reference: every layer, final scores, greedy decoding of 4 prompts | Hugging Face transformers | 36 / 36 checks |
| GPU engine: 28 layers + scores + greedy tokens, 11 kernel setups × 4 prompts; a 600-token prompt, batched against one position at a time; generation modes; the subgroup kernel at every setting the model uses, and the one-job attention at both cache formats | Hugging Face (16-bit), NumPy with the same rounded weights (8/4-bit) and the same rounded KV cache (16-bit cache), the CPU | 158 / 158 per format on an M4 Pro, and at 8 and 4 bits on an RTX 3070 Ti |
| JS tokenizer: 583 texts, decoding, streaming, chat template | Hugging Face tokenizers / transformers | 5,429 / 5,429 |

Layers must match to a relative error below 10⁻³, and greedy decoding must choose the same token at
every step. With a 16-bit cache the layer bound is 3 × 10⁻³: rounding to 16 bits is a step, and
float32 differences of 10⁻⁵ occasionally land a cached number on the neighbouring 16-bit value,
which compounds over 28 layers. So those setups get one more check: after the first layer, the run
must be closer to the 16-bit answer key than to the 32-bit one.

## Layout

```
web/engine/        the engine: gpu.js, weights.js, kernels.js (all WGSL), model.js, tokenizer.js,
                   stream.js, measure.js, stats.js
cuda/              the decode kernel ported to CUDA, with a benchmark, run on a Tesla T4
web/               index.html + app.js + charts.js (explainer), test, bench and tune pages,
                   compare.html (this engine and WebLLM on one test, ?trace to count WebGPU calls),
                   gpucheck.html (features, limits and ?peak arithmetic throughput)
ref/               NumPy reference model and quantizer
checks/, run       checks for the reference model:  ./run 08
tools/             export_quant.py, quant_eval.py, make_golden.py, make_tokenizer_cases.py,
                   make_reference.py
golden/            answer keys recorded from Hugging Face (and from NumPy for 8/4-bit)
results/           recorded measurements shown on the page
lessons/           notes that walk through each part of the code
```

## Limits and next steps

- The small per-layer matrices reach 199–234 GB/s against 258 GB/s for the big output table. A
  few microseconds of start-up and wind-down per dispatch add up over 146 dispatches; the CUDA
  port measures about 4 µs a call on a T4. One persistent kernel per layer would recover part of
  that.
- The prompt's matrix × matrix kernel reaches 2.25 TFLOPS with 4 × 4 register tiles, 37% of the
  6.0 TFLOPS this GPU measures. Bigger tiles, or subgroup matrix operations where the browser
  offers them, would go further.
- Long conversations still slow down: attention reads the whole cache every token.
- The batched prompt needs 32-wide subgroups for its attention kernel; elsewhere the prompt goes
  one position at a time.
- The subgroup kernels need 32-wide subgroups; elsewhere, or if the check when a model loads finds
  them giving wrong answers, the engine falls back to the workgroup kernels. Tested with Chrome on
  an Apple M4 Pro (macOS) and an NVIDIA RTX 3070 Ti Laptop GPU (Windows 11, Direct3D 12), where
  every check passes. The NVIDIA run found two bugs that Apple's GPU had hidden; see
  [results/nvidia-rtx-3070-ti.md](results/nvidia-rtx-3070-ti.md). The one-job attention, written
  after that run to avoid both, is also checked against the CPU when a model loads (falling back
  to the split attention if it's wrong).
- Rows per subgroup are tuned per GPU. The M4 Pro is best at 2, and the CUDA port of the same
  kernel, run on a Tesla T4, at 4. The RTX 3070 Ti wants 8 to 16, with MLP down's rows split
  between 3 subgroups: that took its subgroup kernel from 178 tokens/s, slower than the fused
  workgroup kernels' 262, to 320, and the whole engine to 345 at 8 bits and 359 at 4. NVIDIA GPUs
  get those settings and every other GPU the M4 Pro's; the tune page measures them. On the T4,
  one token's matrices take 2.8–2.9 ms, about the same as on the M4 Pro ([`cuda/`](cuda/)).

## License

The code is MIT-licensed; see [LICENSE](LICENSE). Qwen3-0.6B and its tokenizer are from the Qwen
team under Apache-2.0, and the 8- and 4-bit weights on Hugging Face keep that license. The answer
keys in `golden/` and `web/test/` are outputs of that model and tokenizer.

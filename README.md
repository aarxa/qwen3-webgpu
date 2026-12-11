# Qwen3 in a browser tab, from scratch

[![A language model, in this tab: tokens per second rising from 129 to 292 as each optimization is added](web/og.png)](https://aarxa.github.io/qwen3-webgpu/)

**Try it: <https://aarxa.github.io/qwen3-webgpu/>.** It needs a browser with WebGPU, such as a
recent Chrome or Edge on a desktop. The 8-bit weights are a 633 MB download from Hugging Face,
kept by the browser after the first visit.

An LLM inference engine written from scratch in WebGPU. It runs
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on the GPU from inside a browser tab, at
**292 tokens/s with 8-bit weights on an Apple M4 Pro**. On the same Mac, in one page and on one
test, it decodes 2.1× as fast as [WebLLM](https://github.com/mlc-ai/web-llm) at 16 bits and 3.2× at
4 bits ([below](#next-to-webllm)).

Every piece is hand-written: the safetensors parser, the 32 compute shaders, the BPE tokenizer, the
8- and 4-bit quantizer and the sampler. There are no ML libraries and no runtime: about 3,100 lines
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
| 16-bit (original) | 1.19 GB | **187** | 223 GB/s (82% of peak) | 100% |
| 8-bit | 633 MB | **292** | 185 GB/s (68%) | 97.5% |
| 4-bit (8-bit output table) | 413 MB | **360** | 149 GB/s (54%) | 82.4% |

Decoding one token means reading every weight once, so speed is set by memory bandwidth.
"Weight bandwidth" is bytes read per token × tokens/s. A 256-token prompt reaches its first token
in 110 ms at 8 bits, against 695 ms one position at a time. The step-by-step speed-ups are below. The
full write-up, with per-kernel timings, the kernel tuning sweep, the prompt kernel and what limits
speed now, is in [RESULTS.md](RESULTS.md).

| Each rung adds one idea (8-bit) | Tokens/s |
| --- | --- |
| One thread per output row; CPU waits for each token | 129 |
| + keep the decode loop on the GPU, 12 tokens queued ahead | 153 |
| + workgroup matrix kernel (shared-memory input, tree reduction) | 182 |
| + fused kernels (norms, residuals, SiLU, RoPE) and split-context attention | 236 |
| + subgroup matrix kernel (`subgroupAdd`, no barriers, rows per lane autotuned) | 292 |
| Best kernels without a KV cache, for comparison | 9.4 |

### Next to WebLLM

[`web/compare.html`](web/compare.html) runs this engine and WebLLM 0.2.89 in one page on the same
Mac: the same 19-token prompt, greedy decoding, 128 new tokens with the end-of-answer token
ignored, and one timer for both. Runs alternate between the two engines; medians of 7.

| Weights | This engine | WebLLM | |
| --- | --- | --- | --- |
| 16-bit (both read 1,192 MB per token) | **186** tokens/s | 89 (`q0f16`) | 2.1× |
| 4-bit (413 MB per token here, 335 MB in WebLLM) | **357** tokens/s | 112 (`q4f16_1`) | 3.2× |

At 16 bits both engines read the same bytes per token, so the gap isn't the weight format: this
engine streams weights at 222 GB/s, WebLLM at 106. A trace of WebGPU calls finds 476 GPU jobs per
token in WebLLM against 202 here, and a wait for the GPU after every token where this engine
queues 12 ahead. Forcing this engine to wait for every token costs it about 1 ms per token; giving
each job its own compute pass, as WebLLM does, costs it nothing. The rest is GPU time: WebLLM's
GPU is still working 7–10 ms after the page sends a token's last job. WebLLM's kernels weren't
timed one by one, so which of them take the time is open. WebLLM does reach the first token sooner
on this short prompt (about 25 ms against 32–51 ms). Details are in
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
- `web/bench.html?format=q8`: the speed-up ladder and per-kernel profiles.
- `web/tune.html?format=q8`: the rows-per-subgroup sweep for each matrix shape.

To host the demo, put the `Qwen3-0.6B-q8` and `-q4` folders, plus `config.json` and `tokenizer.json`
in `Qwen3-0.6B`, somewhere that serves them with CORS (a Hugging Face model repo works). Then open
the page with `?models=<that url>`.

## How it works

- **Loading.** `weights.js` parses safetensors by hand and streams each tensor from the network
  straight into a mapped GPU buffer, never holding the 1.5 GB file in memory. Q, K and V are packed
  into one matrix and gate and up into another, so one kernel reads each. The download is split in
  two with `ReadableStream.tee()`: one copy goes to the GPU, the other into the browser's Cache
  Storage, so the next visit loads from disk. An interrupted download is never stored.
- **One token is a fixed list of about 200 dispatches.** The position counter, the attention
  dispatch size (via `dispatchWorkgroupsIndirect`) and the chosen token all live on the GPU. The CPU
  queues 12 tokens ahead and only ever reads back token ids.
- **Matrix × vector is most of the time** (85–88% at short contexts). There are three kernels, from one thread per row to a
  subgroup kernel where 32 lanes own whole rows: input in registers, one `subgroupAdd` per row, no
  shared memory, no barriers. The number of rows per subgroup was tuned per shape: the sweet spot
  is each lane loading about 64 bytes of weights per step, whatever the format.
- **Fusion.** RMSNorm is folded into the next matrix kernel: the 32 lanes see all of x, so the sum
  of squares is one more `subgroupAdd`. Residual adds, SiLU × up, per-head norm, RoPE and the KV
  cache write are folded in too.
- **Attention, split along the context.** Each (KV head, 32-position chunk) pair gets its own
  workgroup: scores, a softmax within the chunk, and a weighted sum of V. A second kernel merges the
  chunks by rescaling with each chunk's max. This is the flash-decoding idea.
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
| GPU engine: 28 layers + scores + greedy tokens, 9 kernel setups × 4 prompts; a 600-token prompt, batched against one position at a time; generation modes | Hugging Face (16-bit), NumPy with the same rounded weights (8/4-bit) and the same rounded KV cache (16-bit cache) | 128 / 128 per format |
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
  few microseconds of start-up and wind-down per dispatch add up over about 200 dispatches; the
  CUDA port measures about 4 µs a call on a T4. One persistent kernel per layer would recover
  part of that.
- The prompt's matrix × matrix kernel reaches 2.25 TFLOPS with 4 × 4 register tiles, 37% of the
  6.0 TFLOPS this GPU measures. Bigger tiles, or subgroup matrix operations where the browser
  offers them, would go further.
- Long conversations still slow down: attention reads the whole cache every token.
- The batched prompt needs 32-wide subgroups for its attention kernel; elsewhere the prompt goes
  one position at a time.
- The subgroup kernels need 32-wide subgroups; elsewhere the engine falls back to the workgroup
  kernels. Tested on Apple Silicon with Chrome.
- Rows per subgroup were tuned on the M4 Pro, where 2 rows is best. The CUDA port of the same
  kernel, run on a Tesla T4, is best at 4, so other GPUs may want their own settings; the tune
  page measures them. On the T4, one token's matrices take 2.8–2.9 ms, about the same as here
  ([`cuda/`](cuda/)).

## License

The code is MIT-licensed; see [LICENSE](LICENSE). Qwen3-0.6B and its tokenizer are from the Qwen
team under Apache-2.0, and the 8- and 4-bit weights on Hugging Face keep that license. The answer
keys in `golden/` and `web/test/` are outputs of that model and tokenizer.

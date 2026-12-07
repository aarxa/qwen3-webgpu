# Lessons: how every part of the engine works

A reading path through the code, from one weights file to the page. Each lesson explains one idea
with real numbers from Qwen3-0.6B, points at the exact code, and ends with a way to rebuild it
yourself and questions to answer in your own words. Interviewers ask about exactly these things.

Do them in order; each one leans on the ones before.

## Part 1: the model, in NumPy on the CPU

A plain reference implementation that generates the same text as Hugging Face, token for token.
Slow, but every number is easy to inspect, and it is the answer key for the GPU engine. The code is
in `ref/`; `./run NN` checks lesson NN.

| Lesson | Idea | Code |
| --- | --- | --- |
| [01](01-weights/LESSON.md) | The weights file: safetensors and bf16 | `ref/weights.py` |
| [02](02-tokens/LESSON.md) | Text → tokens → vectors: tokenizer, chat template, embedding | `ref/tokenizer.py` |
| [03](03-rmsnorm/LESSON.md) | RMSNorm | `ref/layers.py` |
| [04](04-projections/LESSON.md) | Linear layers and the shapes of grouped-query attention | `ref/layers.py`, `ref/model.py` |
| [05](05-rope/LESSON.md) | RoPE: how the model knows word order | `ref/layers.py` |
| [06](06-attention/LESSON.md) | Attention with a KV cache | `ref/layers.py` |
| [07](07-mlp/LESSON.md) | The MLP: SwiGLU | `ref/layers.py` |
| [08](08-model/LESSON.md) | The whole model, and generating text | `ref/model.py` |

## Part 2: the engine, in WebGPU

| Lesson | Idea | Code |
| --- | --- | --- |
| [09](09-webgpu/LESSON.md) | WebGPU basics, and streaming 1.5 GB of weights into GPU buffers | `web/engine/gpu.js`, `stream.js`, `weights.js` |
| [10](10-decode-step/LESSON.md) | One token as ~200 dispatches; keeping the loop on the GPU; picking the next token | `web/engine/model.js`, `kernels.js` |
| [11](11-matvec/LESSON.md) | Matrix × vector: why decode is memory-bound, and three kernels from naive to subgroups | `web/engine/kernels.js`, `web/tune.html` |
| [12](12-fusion-attention/LESSON.md) | Kernel fusion, and attention split along the context | `web/engine/kernels.js` |

## Part 3: smaller and faster

| Lesson | Idea | Code |
| --- | --- | --- |
| [13](13-quantization/LESSON.md) | 8- and 4-bit weights: groups, scales, scale search, measuring quality | `ref/quant.py`, `tools/` |
| [14](14-tokenizer-js/LESSON.md) | The tokenizer in JavaScript: byte-level BPE, the pre-tokenizer, streaming decode | `web/engine/tokenizer.js` |
| [15](15-measuring/LESSON.md) | Measuring honestly: GPU timestamps, the profiler, the benchmark, the page | `web/engine/model.js`, `web/bench.js`, `web/app.js` |
| [16](16-prefill/LESSON.md) | Batched prefill: the prompt as matrix × matrix, and the time to first token | `web/engine/kernels.js`, `model.js` |

The finished numbers are in [RESULTS.md](../RESULTS.md).

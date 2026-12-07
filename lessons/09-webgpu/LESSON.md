# Lesson 9: WebGPU basics, and streaming the weights

## 1. The big picture

Part 2 runs part 1's math on the GPU, in a browser tab, through **WebGPU**. The math moves into small GPU
programs, **kernels** (compute shaders), written in **WGSL**. JavaScript does the rest, through
`web/engine/gpu.js` (99 lines):

```
navigator.gpu ─► adapter ─► device
                              ├─ createBuffer        weights, activations, KV cache
                              ├─ createShaderModule ─► createComputePipelineAsync      one kernel
                              ├─ createBindGroup     "binding 0 is this buffer, binding 1 is that one"
                              └─ queue.submit( encoder ─► compute pass ─► dispatch, dispatch, ... )
```

## 2. Adapter, device, features and limits

`initGPU` (`web/engine/gpu.js:3`). An **adapter** is one physical GPU as the browser sees it; a **device** is
the engine's connection to it, and gets only what is asked for when it is created:

- **Optional features** (`gpu.js:12`), each requested only if the adapter has it: `subgroups` (lesson 11's
  fastest kernel), `timestamp-query` (GPU timing, lesson 15) and `shader-f16`. No kernel turns on
  `shader-f16`; the engine's float16 numbers are unpacked with `unpack2x16float`, which needs no feature.
- **Limits** (`gpu.js:17`). Unless asked, a device gets the spec's defaults, whatever the hardware can do.
  `maxBufferSize` defaults to 256 MiB (268,435,456 bytes) and `maxStorageBufferBindingSize`, the most one
  kernel input can see, to 128 MiB (134,217,728 bytes). The 16-bit embedding table is
  151,936 × 1,024 × 2 = **311,164,928 bytes**, over both; the 8-bit one, 155,582,464 bytes, is still over
  the second. So `initGPU` asks for the adapter's own maximums. The other raised limits are headroom:
  every kernel fits the defaults (at most 8 storage buffers, 256 invocations per workgroup, and 16,384
  bytes of workgroup memory, exactly the default, in lesson 16's `matmul`).

## 3. Buffers

A **buffer** is a block of GPU memory with a fixed size and fixed **usage flags**; the browser rejects any
use that wasn't declared. `STORAGE`: kernels read and write it. `COPY_SRC` / `COPY_DST`: copies out of and
into it (`queue.writeBuffer` counts as a copy in). `MAP_READ`: the CPU can map it to read, allowed only
together with `COPY_DST`. `INDIRECT`: a dispatch can read its size from it (lesson 10).

`gpu.buffer(size, usage, label)` (`gpu.js:40`) always adds both copy flags and rounds the size up to a
multiple of 16. Small uploads (the RoPE tables, the prompt's token ids, the 32-byte state) use
`queue.writeBuffer` (`gpu.js:48`). Big ones use **`mappedAtCreation: true`**: the buffer is born **mapped**,
meaning the CPU can see its memory. `getMappedRange()` returns an `ArrayBuffer` over it, the CPU writes,
and `unmap()` hands the buffer to the GPU for good. The size must be a multiple of 4.

## 4. Kernels: shader modules and pipelines

The smallest kernel is the residual add used when fusion is off (`web/engine/kernels.js:450`), here with
N = 1,024 filled in:

```wgsl
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < 1024u) { x[g.x] = x[g.x] + y[g.x]; }
}
```

- One run of `main` is an **invocation**: one GPU thread, with its own `global_invocation_id`.
- Invocations come in **workgroups**, here of 256, each run on one GPU core. A workgroup's invocations can
  share fast on-chip **workgroup memory** and wait for each other at `workgroupBarrier()`; different
  workgroups can't wait for each other.
- A **dispatch** launches a grid of workgroups: `dispatchWorkgroups(4)` runs 4 × 256 = 1,024 invocations.

Each kernel in `kernels.js` is a template string with the sizes baked in (`${N}u`), so every matrix shape
gets its own compiled variant. `gpu.pipeline(key, code)` (`gpu.js:53`) compiles one: `createShaderModule`,
`getCompilationInfo` to report WGSL errors with line numbers, then `createComputePipelineAsync`. The model
compiles all its variants at startup, in parallel (`web/engine/model.js:173`). `layout: "auto"`
(`gpu.js:64`) lets the browser derive the **bind group layout** (which bindings exist, of what kind) from
the WGSL. The price: a bind group made from one pipeline's automatic layout works only with that pipeline.

## 5. Bind groups, and binding part of a buffer

A **bind group** fills a kernel's bindings with real buffers (`gpu.bindGroup`, `gpu.js:73`). The model's
never change, so each is made once and cached by name (`_bg`, `model.js:220`). An entry can also be
`{buffer, offset, size}`, a **sub-range**: the kernel sees only that slice, as if it were the whole array.
With fusion off, the k projection binds rows 2,048 to 3,071 of the packed `qkv` matrix (section 6) and
writes floats 2,048 to 3,071 of the `qkv` activations (`model.js:308`; weight slices come from `_mat`,
`model.js:238`).

**A storage binding's offset must be a multiple of `minStorageBufferOffsetAlignment`, 256 bytes by
default.** The engine's offsets all are:

| Sub-range | Offset in bytes | ÷ 256 |
| --- | --- | --- |
| k rows of `qkv`, 16-bit | 2,048 × 1,024 × 2 = 4,194,304 | 16,384 |
| k rows of `qkv`, 8-bit; their scales (2 bytes per 32 weights) | 2,097,152; 131,072 | 8,192; 512 |
| k slot of the `qkv` activations | 2,048 × 4 = 8,192 | 32 |

A 16-bit matrix with 1,000 columns would break the rule: row 1,000 starts at byte 2,000,000, not a
multiple of 256. Then the slice needs its own buffer, or the kernel takes the row offset as a number.

**Recording and running work.** Nothing runs until it is submitted (`_submit`, `model.js:387`):

```js
const enc = device.createCommandEncoder();
const pass = enc.beginComputePass();
pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(x, y);   // once per kernel
pass.end();
device.queue.submit([enc.finish()]);
```

The encoder records a **command buffer**; `submit` puts it on the device's **queue** and returns at once.
The GPU runs the dispatches in order, and each sees everything earlier ones wrote, so the end of a dispatch
is a global barrier: the one point where every workgroup has finished. Reading back (`GPU.read`,
`gpu.js:82`): copy into a **staging buffer** (`MAP_READ | COPY_DST`), submit, then
`await staging.mapAsync(GPUMapMode.READ)`, which resolves only when the GPU has finished everything
submitted before it. Copy the bytes out (`getMappedRange().slice(0)`) before `unmap()` detaches them. The
round trip is slow however few bytes it carries, so the engine reads back only token ids (lesson 10).

## 6. Streaming the weights

`ByteStream` (`web/engine/stream.js:5`) reads a download chunk by chunk as it arrives, through
`response.body.getReader()`. It keeps one chunk and a position: `readInto(target)` (`stream.js:25`) fills
`target` from as many chunks as it takes, `skip(n)` (`stream.js:41`) throws bytes away.

**16-bit: safetensors.** `loadSafetensors` (`web/engine/weights.js:78`) reads the header as in lesson 01
(35,552 bytes here), then walks the tensors in file order. The file sorts them by name: `lm_head.weight`
first, then `model.embed_tokens.weight`, then the layers as strings (0, 1, 10, 11, ..., 19, 2, 20, ...),
and inside a layer `k_proj` comes before `o_proj`, `q_proj` and `v_proj`. `bf16Plan` (`weights.js:16`)
says where each tensor goes: a GPU buffer name, a byte offset in it, and the buffer's size. Two sets of
matrices are **packed** into one buffer each, so one kernel reads q, k and v together, and gate and up:

```
L0.qkv: 4,096 × 1,024, 8,388,608 bytes        L0.gateup: 6,144 × 1,024, 12,582,912 bytes
rows     0..2,047  q_proj  offset 0           rows     0..3,071  gate_proj  offset 0
rows 2,048..3,071  k_proj  offset 4,194,304   rows 3,072..6,143  up_proj    offset 6,291,456
rows 3,072..4,095  v_proj  offset 6,291,456
```

`BufferFiller` (`weights.js:46`) creates a buffer, mapped, when the first of its tensors arrives, and
counts its parts (3 for `qkv`, 2 for `gateup`, 1 otherwise). `readInto` copies each tensor from the network
chunk straight into the mapped memory (`weights.js:103`), and the last part's `done` unmaps it. JavaScript
never holds the file, only the current chunk and whatever is mapped at that moment.

**Tied embeddings.** `lm_head.weight` has no plan entry, so it is skipped. `config.json` says
`"tie_word_embeddings": true`, and the two tables in the file are byte-for-byte identical, so the engine
scores tokens against `embed` and saves 311 MB of GPU memory. The bytes still come down the wire: of a
1,503,300,328-byte download, 1,192,099,840 bytes are kept.

**8- and 4-bit: manifest.json + weights.bin.** `tools/export_quant.py` does the work offline: it quantizes
(lesson 13), packs, and writes every GPU buffer's bytes back to back into `weights.bin`, in the order of
`manifest.json`'s `buffers` list (`{"key": "embed.q", "size": 155582464}, ...`). Each matrix is two
buffers: `.q` holds the small whole numbers, `.s` one float16 scale per 32 weights. That is 339 buffers
(3 + 28 × 12): 633,364,480 bytes at 8 bits, 413,163,520 at 4 bits (which keeps the output table at 8). So
`loadQuantized` (`weights.js:114`) is one loop: per entry, create a mapped buffer of that size, `readInto`
it, unmap.

**Keeping a copy in the browser.** Both loaders get their response from `fetchCached` (`stream.js:78`),
built on the **Cache Storage API**: HTTP responses stored by URL, under the script's control, kept across
visits. A stored copy is read from disk (`fromCache: true`). Otherwise `response.body.tee()`
(`stream.js:88`) splits the download into two identical streams, one for the loader, one for `cache.put`.
`cache.put` completes only when its stream does, so an interrupted download is never stored; the `stored`
promise reports the outcome. `loadQuantized` passes `expectedBytes`, the manifest's total, and a stored
copy with a different `content-length` is stale and deleted (`stream.js:84`). `loadSafetensors` reads to
the end before cancelling (`drain`, `weights.js:109`), so the cached copy is complete. One cost: `tee()`
goes at the pace of the faster branch, so the slower one's chunks wait in memory. `cachedBytes()` and
`clearCachedWeights()` (`stream.js:96-107`) let the page show and delete the copy.

## 7. Read it, then rebuild it

The finished code: `loadQuantized` (`web/engine/weights.js:114-134`). Copy `weights.js` somewhere safe,
delete that function's body, and write it again from section 6, keeping `fetchCached` and `ByteStream`.
Then check it. From the project root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Open <http://localhost:8765/web/test.html?format=q8>. The page loads the 8-bit weights with your function,
runs every kernel setup on four answer-key prompts, and checks all 28 layers, the scores and the greedy
tokens; one wrong byte shows up as errors far above 10⁻³. Every line must be a ✓, ending in "all 128
checks pass" on a GPU with 32-wide subgroups. Next, rewrite the loop in `loadSafetensors` (keep `bf16Plan`
and `BufferFiller`) and check it with `web/test.html?format=bf16`, which compares against Hugging Face.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `new Uint8Array(buf.getMappedRange())` is the target for `readInto`, which fills exactly its length.
- Unmap each buffer: a kernel can't use a mapped one. Pass `{ useCache: false }` to skip the saved copy.
- Return `{ format, buffers, manifest, fromCache, stored }`: `Qwen3GPU` reads `manifest.layerBits` and
  `manifest.embedBits`; the page reads the other two.
- For `loadSafetensors`: `data_offsets` count from the start of the data section; `skip` the gaps and the
  tensors with no plan entry; call `filler.done(key)` after each tensor.

</details>

## 8. Check your understanding

1. Compare the 16-bit and 8-bit embedding tables' sizes with 134,217,728 bytes. Would a 4-bit table plus
   its scales still need the raised binding limit?
2. The file stores `k_proj` before `q_proj`. How does the loader still produce a `qkv` buffer with q's
   rows first, and at which moment is that buffer unmapped?
3. Why does `mapAsync` cost about the same for 4 bytes as for 4 KB? What does that mean for a generation
   loop?
4. A re-exported `weights.bin` has exactly the same size as the stored one. What does `fetchCached` do,
   and how would you make it notice the change?
5. Interview: the 16-bit download is 1.5 GB but the GPU keeps 1.19 GB. Where do the other 311 MB go, and
   why is that safe for this model but not for every model?

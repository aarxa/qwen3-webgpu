# Lesson 13: Quantization: 8-bit and 4-bit weights

## 1. Why fewer bits per weight

Making one token reads every weight once, so a token can't be faster than the time it takes to stream the
weights from memory. Fewer bytes per weight means fewer bytes per token. RESULTS.md section 1:

| Weights | Read per token | Tokens/s | Same top token as 16-bit |
| --- | --- | --- | --- |
| 16-bit | 1,192 MB | 194 | 100% |
| 8-bit | 633 MB | 318 | 97.5% |
| 4-bit | 413 MB | 386 | 82.4% |

**Quantization** stores each weight as a small whole number plus a scale shared with its neighbors.

## 2. Groups of 32, one scale each

Each row of a matrix is cut into groups of `GROUP` = 32 weights (`ref/quant.py:18`). Every group gets one
float16 **scale** s, and each weight becomes a whole number q:

```
weight ≈ q · s        q in -128..127 (8 bits) or -8..7 (4 bits)
```

There is no offset ("zero point"), so 0 stays exactly 0: **symmetric** quantization. The scale adds 16 bits
per 32 weights (8.5 and 4.5 bits per weight). A large weight only coarsens its own group's steps.

**Choosing the scale** (`quantize`, `ref/quant.py:25-47`). The plain choice is `base = extreme / -qmax`
(line 32), where `extreme` is the group's largest-magnitude weight and qmax is 128 or 8. That weight then
lands exactly on -qmax, the end of the range with the extra value, whatever its sign (a positive extreme
gives a negative scale, which is fine). The code then tries `SEARCH`, 17 factors from 0.75 to 1.15 in steps
of 0.025 (line 19), rounds each candidate scale to float16 first (the GPU will see the rounded scale),
rounds and clips the group, and keeps the candidate with the least squared error, per group.

Worked example: the first group of row 0 of layer 0's Q matrix, at 4 bits.

```
largest weight 0.0374  →  plain scale 0.0374 / -8 = -0.00467   squared error 5.92e-5
best factor 0.9        →  scale -0.00420                       squared error 5.32e-5 (10% less)
the largest weight now maps to 0.0374 / -0.00420 = -8.9, clipped to -8
```

One weight gets a little worse so the other 31 get finer steps. Over whole matrices (layer 0's `q_proj`,
layer 10's `down_proj`) the search cuts squared error by 10 to 12% at 4 and 8 bits. RESULTS.md section 5:
at 4 bits it is worth 6 points of top-1 agreement (76.4% → 82.4%).

## 3. Packing the bits

`pack` (`ref/quant.py:56-66`) writes the bytes exactly as the GPU reads them. At 8 bits, one signed byte per
weight. At 4 bits, eight weights per u32, each stored as **q + 8** (0 to 15), weight k in bits 4·(k mod 8)
and up:

```
q         = [-8, -3,  0,  1,  7,  2, -1,  5]
q + 8     = [ 0,  5,  8,  9, 15, 10,  7, 13]    hex digits 0 5 8 9 f a 7 d
u32       = 0xd7af9850                          read the hex digits right to left
on disk   = 50 98 af d7                         little-endian
```

The +8 offset makes every nibble a plain unsigned number: the GPU masks it out and subtracts 8.

## 4. The file format and the answer keys

`tools/export_quant.py` writes, for each format in `FORMATS` (`ref/quant.py:70-75`):

- `models/Qwen3-0.6B-<fmt>/manifest.json`: `format`, `layerBits`, `embedBits`, `group`, `bytesPerToken`
  and a list of buffers, each `{key, size}` (`export_quant.py:81-86`).
- `models/Qwen3-0.6B-<fmt>/weights.bin`: every buffer's bytes, one after another, in manifest order.
- `golden/<fmt>/`: answer keys from the NumPy model run with exactly these rounded weights (`:91-109`).

Each matrix becomes two buffers, `.q` (packed numbers) and `.s` (float16 scales, two per u32). Q/K/V are
stacked into one `qkv` matrix and gate/up into `gateup` (`export_quant.py:69-72`); norm weights stay bf16.
`weights.bin` is 633,364,480 bytes at 8 bits and 413,163,520 at 4; `bytesPerToken` leaves out the 131,072
bytes of norm weights. The answer keys use the *same* rounded weights as the GPU, so on the test page any
difference is a GPU bug, not rounding. How much rounding hurts is a separate question (section 6).

`loadQuantized` (`web/engine/weights.js:114`) fetches the manifest with `cache: "no-cache"` and streams
`weights.bin` into one GPU buffer per entry. `fetchCached` (`web/engine/stream.js:78`) also keeps a copy in
the browser's Cache Storage and drops it if its size differs from the manifest's total. Size is the only
check, so after a re-export with the same shapes, press "Delete them" on the explainer page.

## 5. Why the shared table stays at 8 bits

Qwen3-0.6B uses one 151,936 × 1,024 table both to look up a token's vector and to score every token at the
end. The engine keeps one `embed` buffer for both jobs (`web/engine/model.js:306` and `:354`), and the
export copies the rounded table to `lm_head.weight` (`export_quant.py:64`). In the 4-bit format,
`embed_bits` stays 8: the table turns the final vector into scores directly, with no later layer to average
its errors out. RESULTS.md section 5: a 4-bit table too gives 79.9% top-1 instead of 82.4%, KL 0.291
instead of 0.267. The price: the table is 155.6 MB of numbers plus 9.7 MB of scales, read in full every
token. At 4 bits it would be 87.5 MB, about 0.3 ms less per token at 258 GB/s.

## 6. Measuring quality

`tools/quant_eval.py` runs the 16-bit NumPy model and each rounded version on the 4 answer-key prompts
(199 prompt positions) and compares:

- **Top-1 agreement:** at how many positions the highest-scoring next token is the same (`quant_eval.py:69`).
- **KL divergence:** `KL(P‖Q) = Σ p · (log p − log q)` in nats, P the 16-bit model's next-token distribution
  and Q the rounded model's (`:71-72`), averaged over positions. 0 means identical. Unlike top-1 it sees
  the whole distribution.
- **Greedy match:** generate up to 40 tokens greedily with both and count matches before the first
  difference (`:73-77`). The two short prompts reach end of text after 7 and 14.

| Variant (`results/quant_eval.json`) | Top-1 | KL | Greedy match |
| --- | --- | --- | --- |
| 8-bit (shipped) | 97.5% | 0.0022 | 7/7, 14/14, 40/40, 40/40 |
| 4-bit (shipped) | 82.4% | 0.2673 | 7/7, 1/14, 40/40, 4/40 |
| 4-bit, plain rounding | 76.4% | 0.2895 | 7/7, 1/14, 3/40, 4/40 |
| 4-bit, 4-bit output table too | 79.9% | 0.2913 | 7/7, 1/14, 40/40, 7/40 |

Greedy match is harsh (after one different token the text takes a new path) and noisy: the last row
matches 7/40 on the long prompt, more than the shipped 4/40, while losing on top-1 and KL.

## 7. On the GPU

Two of the helpers every quantized kernel includes (`web/engine/kernels.js:628-642`):

```wgsl
fn i8x4(u: u32) -> vec4<f32> {
  let v = vec4<i32>(bitcast<i32>(u << 24u), bitcast<i32>(u << 16u), bitcast<i32>(u << 8u), bitcast<i32>(u));
  return vec4<f32>(v >> vec4<u32>(24u));
}
fn scale_at(gi: u32) -> f32 {
  let v = unpack2x16float(S[gi >> 1u]);
  return select(v.x, v.y, (gi & 1u) == 1u);
}
```

- **`i8x4`**: byte 0 is the lowest. `u << 24u` moves it to the top; on an `i32`, `>> 24u` is an arithmetic
  shift that copies the sign bit down, so the byte comes out sign-extended. Same for bytes 1 to 3.
- **`i4lo` / `i4hi`**: weights 0 to 3 and 4 to 7 of a word: shift each nibble down, mask with 15, subtract 8.
- **`scale_at`**: two float16 scales per u32; `unpack2x16float` gives both, `gi & 1` picks one.

The scale comes out of each group's sum, `Σ (q_k · s) · x_k = s · Σ q_k · x_k`, so a group costs 32
multiply-adds and one multiply (`acc += group_dot(...) * scale_at(gi)`, `kernels.js:690`). A group is 32
bytes at 8 bits (two `vec4<u32>` loads) and 16 bytes at 4 bits (one).

## 8. Why 35% fewer bytes is only 23% faster

413 MB is 35% less than 633 MB, but 318 → 386 tokens/s is only 21% faster. Before attention went into one
job (lesson 12, section 8) it was 292 → 360, 23%, and the 128-position profiles from then
(`results/raw/before-one-job-attention/bench-q8-profile.json` and `bench-q4-profile.json`, recorded in
separate runs) show why.
The times are for each job timed on its own; they add up to 3.22 ms per token at 8 bits and 2.54 ms at 4
(the whole step, with the switches between kernels, takes 3.38 and 2.79 ms):

| Part of one token | 8-bit | 4-bit |
| --- | --- | --- |
| Layer matrices (Q/K/V, output, gate/up, down) | 468 MB, 2.17 ms, 215 GB/s | 248 MB, 1.50 ms, 165 GB/s |
| Output scores (8-bit table in both) | 0.64 ms | 0.63 ms |
| Attention and small kernels | 0.40 ms | 0.41 ms |

1. **Only the layer matrices shrink.** About 1.05 ms per token is the same in both formats.
2. **The layer matrices run at lower bandwidth.** They read 47% fewer bytes but take 31% less time. Each
   matrix is half the size, so the fixed start-up and tail of every dispatch weigh more (RESULTS.md
   section 3), and each loaded byte now holds two weights to unpack and multiply. The switches between
   the shorter kernels weigh more too: the whole step is 10% longer than its parts at 4 bits, 5% at 8.

## 9. Read it, then rebuild it

The finished code: `quantize` and `pack` in `ref/quant.py:25-66`, about 35 lines. Copy the file somewhere
safe, delete both bodies, and write them again from sections 2 and 3. Then, from the project root, rebuild
layer 0's output projection and compare it byte for byte with the shipped `weights.bin`:

```python
import json, sys; sys.path.insert(0, ".")
from ref.weights import load_safetensors
from ref.quant import quantize, pack
w = load_safetensors("models/Qwen3-0.6B/model.safetensors")["model.layers.0.self_attn.o_proj.weight"]
for fmt, bits in (("q4", 4), ("q8", 8)):
    bufs = json.load(open(f"models/Qwen3-0.6B-{fmt}/manifest.json"))["buffers"]
    offset = {b["key"]: sum(c["size"] for c in bufs[:i]) for i, b in enumerate(bufs)}
    q, s = quantize(w, bits)
    with open(f"models/Qwen3-0.6B-{fmt}/weights.bin", "rb") as f:
        for key, mine in (("L0.o.q", pack(q, bits)), ("L0.o.s", s.astype("<f2").tobytes())):
            f.seek(offset[key]); print(fmt, key, "match" if f.read(len(mine)) == mine else "DIFFERENT")
```

All four lines must say `match`. Then `python3 tools/quant_eval.py --quick` must print 97.5% and 0.0022 for
q8, 82.4% and 0.2673 for q4. It rewrites `results/quant_eval.json` with only those two rows, so copy that
file first and put it back afterwards.

<details>
<summary>Hints (open only if you're stuck)</summary>

- Reshape `[N, K]` to `[N, K / 32, 32]` and work on the last axis; `np.take_along_axis` picks the extreme.
- Round each candidate scale with `.astype(np.float16)` before using it, and guard against a zero scale.
- Keep a running best per group with `np.where(err < best_err, ...)` for q, scale and error.
- For 4 bits: `q + 8` as `uint32`, reshaped to `[N, K / 8, 8]`; OR in column i shifted left by `4 * i`.

</details>

## 10. Check your understanding

1. Why does the search round each candidate scale to float16 *before* measuring its error?
2. Why store 4-bit numbers as q + 8 instead of two's-complement nibbles? What does `i8x4` do instead?
3. 4-bit reads 35% fewer bytes per token yet runs only 23% faster. Give two reasons.
4. On the haiku prompt the 4-bit model matches 1 of 14 greedy tokens, yet top-1 agreement is 82.4%. How can
   both be true, and which number would you show to someone choosing a format?
5. One weight in a group is ten times bigger than the other 31. What happens to them at 4 bits, and what
   would you try?

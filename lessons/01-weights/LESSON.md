# Lesson 1: The weights file

## 0. Download the model

From the project folder:

```bash
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

This is Qwen3-0.6B: the smallest model in the Qwen3 family, with the same design as the bigger ones. The main
file, `model.safetensors`, is about 1.5 GB.

## 1. The big picture

An LLM is a function. You give it a list of token ids, and it gives back **one score for every token in its
vocabulary** (Qwen3 has 151,936 of them). Generating text is a loop:

```
"The cat sat on the"  →  ids [ ..5 numbers.. ]  →  model  →  151,936 scores
                                                            highest score: " mat"
"The cat sat on the mat"  →  ids [ ..6 numbers.. ]  →  model  →  ...
```

Inside the model, there are only three parts:

1. **Embedding.** Each token id picks one row from a big table. Row 42 of the table is "what token 42 means",
   as a list of 1,024 numbers.
2. **28 layers, all the same shape.** Each layer does: normalize → attention (each token looks back at the
   tokens before it) → add the result back; normalize → MLP → add the result back.
3. **Output.** Normalize one last time, then score the result against every row of a 151,936-row table.

Each of these steps is only a few lines of NumPy. Everything the model "knows" lives in the numbers it
multiplies by: the **weights**. So step one is reading them.

## 2. The safetensors format

A `.safetensors` file has three parts, one after the other:

```
┌───────────────────────┬──────────────────────────┬────────────────────────────────────┐
│ 8 bytes: N            │ N bytes: JSON header     │ raw tensor data                    │
│ (little-endian uint64)│ (says where each tensor  │ (all the numbers, back to back)    │
│                       │  is and what shape)      │                                    │
└───────────────────────┴──────────────────────────┴────────────────────────────────────┘
```

One entry of the real Qwen3 header looks like this:

```json
"model.norm.weight": {"dtype": "BF16", "shape": [1024], "data_offsets": [1503262720, 1503264768]}
```

Three things to watch for:

- **`data_offsets` count from the start of the data section**, not from the start of the file. The data
  section starts right after the header, at byte `8 + N`.
- `end - start` is the number of bytes. Here that's 2,048 bytes for 1,024 numbers.
- The header also has a key called `__metadata__`. It isn't a tensor, so skip it.

## 3. bf16 in one picture

A float32 is 32 bits: 1 sign bit, 8 exponent bits, 23 mantissa bits.
**bf16 is just the top 16 bits of a float32.** It keeps the sign and all 8 exponent bits, and keeps only 7
mantissa bits.

```
float32:  S EEEEEEEE MMMMMMM MMMMMMMMMMMMMMMM
bf16:     S EEEEEEEE MMMMMMM
          └──────── 16 bits kept ────────┘└─── 16 bits dropped ───┘
```

So to turn bf16 back into float32, **put the 16 bits in the top half and fill the bottom half with zeros**,
which is a left shift by 16.

Worked example:

| bf16 bits | shifted left 16 | as a float32 |
| --- | --- | --- |
| `0x3F80` | `0x3F800000` | 1.0 |
| `0xC040` | `0xC0400000` | -3.0 |

Why models use it: it has the same range as float32 (same exponent bits) at half the memory, and it only gives
up precision, which neural networks tolerate well.

NumPy has no bf16 type. So: read the bytes as `uint16`, widen to `uint32` (so the shift has room), shift left
by 16, then **reinterpret** the bits as `float32`. Reinterpret means `.view(np.float32)`, which keeps the bits
and changes how they're read. Not `.astype(np.float32)`, which converts the value: `.astype` would turn the
integer 16,256 into the float 16256.0.

You'll do exactly this shift again later, inside a WebGPU shader.

## 4. Read it, then rebuild it

The finished code is `ref/weights.py`: `bf16_to_f32(bits)` (section 3) and `load_safetensors(path)`
(section 2), which returns a dict from tensor name to a float32 NumPy array of the right shape and handles
the dtypes `F32`, `F16` and `BF16`. `trace.py` in this folder prints every step on a real tensor:

```bash
python3 lessons/01-weights/trace.py
```

Then make it stick: copy `ref/weights.py` somewhere safe, delete the two function bodies, and write them
again from this page. Only `json`, `struct` and `numpy` are allowed, not the `safetensors` library: that's
what we're replacing. Check your version with:

```bash
./run 01
```

The checker has three parts. Parts A and B use small test values and a tiny test file it makes itself.
Part C checks the real Qwen3 file.

<details>
<summary>Hints (open only if you're stuck)</summary>

- Reading N: `struct.unpack("<Q", eight_bytes)[0]`. `<` means little-endian, `Q` means unsigned 64-bit.
- Reading the whole file into memory with `open(path, "rb").read()` is fine for now.
- Turning bytes into numbers: `np.frombuffer(some_bytes, dtype=np.uint16)`.
- For `F16`, NumPy does have a type: `np.float16`. Convert it with `.astype(np.float32)`.
- Don't forget `.reshape(shape)` at the end.

</details>

The browser engine does the same parsing in JavaScript: `loadSafetensors` in `web/engine/weights.js`
(lesson 09).

## 5. Check your understanding

Answer these in your own words. Short answers are fine.

1. A tensor has dtype `BF16`, shape `[1024]` and `data_offsets` `[0, 2048]`. Why 2,048 bytes?
2. What float do the bf16 bits `0x4000` stand for? Shift them and work it out.
3. After the download, open `models/Qwen3-0.6B/config.json`. The embedding table has one row per token in
   the vocabulary, and each row is `hidden_size` numbers long. What is its shape?

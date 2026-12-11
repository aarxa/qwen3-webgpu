# On an NVIDIA RTX 3070 Ti

NVIDIA GeForce RTX 3070 Ti Laptop GPU (Ampere, 8 GB, driver 621.40), Windows 11, Chrome 158, whose
WebGPU runs on Direct3D 12. On AC power, 10 December 2026. The pages were served from a clone of
this repository with the weights from Hugging Face.

## Two bugs it found

Both are places where WGSL leaves a choice to the GPU. Apple's GPU chose one way, this one the
other, and the engine had only been run on Apple's.

**Lanes didn't come back together after a branch.** For each of its rows r, the subgroup
matrix × vector kernel ended with a `subgroupAdd`, then `if (lane == r) { store }`. On the M4 Pro
the 32 lanes rejoin after each `if`. Here they didn't, so each sum after the first missed the lanes
that had taken a branch. With 2, 4 or 8 rows per subgroup, every row but the first came out wrong,
about 1/2, 3/4 and 7/8 of them, and the chat printed gibberish. `web/sgcheck.html` shows it
directly: four sums in a row, each followed by a store from one lane, saw 32, 31, 30 and 29 lanes.
The kernel now does every sum before the first store.

**`pack2x16float` rounds toward zero.** WGSL lets the conversion from 32 to 16 bits round either
way. Apple's GPU rounds to nearest, ties to even, as NumPy does when it makes the 16-bit cache's
answer key. Here 27,143 of 53,258 test numbers came out different, and every one of them was
rounded toward zero. So the 16-bit cache sat as far from the answer key as from the unrounded
cache, and 21 (8-bit) and 15 (4-bit) of the 16-bit cache checks failed, though the greedy tokens
still matched. The kernels now round with their own `f16_bits`, so every GPU stores the same bits.

To catch the next one of these, a model now runs the subgroup kernel once at every setting it is
about to use when it loads, and compares the answers with the CPU's. If any is off, it uses the
workgroup kernels instead.

## Checks

| Commit | `sgcheck.html` | `test.html`, 8-bit | `test.html`, 4-bit |
| --- | --- | --- | --- |
| b895e1c, before the fixes | – | 52 / 128 | 54 / 128 |
| b92df33, sgcheck added | 88 / 196 | – | – |
| c98c46a, sums before stores | 197 / 197 | 108 / 129 | 114 / 129 |
| ec6c59b, own rounding | 198 / 198 | 129 / 129 | 129 / 129 |

## Speed, 8-bit

Decode, tokens per second (`web/bench.html`):

| Setup | RTX 3070 Ti | M4 Pro |
| --- | --- | --- |
| One thread per row | 64.4 | 128.6 |
| + queue tokens on the GPU | 91.0 | 152.7 |
| + workgroup matrix kernel | 192.7 | 181.5 |
| + fused kernels | 261.9 | 236.0 |
| + subgroup matrix kernel | 178.4 | 292.5 |

The batched prompt runs 256 tokens in 83 ms (3,096 tokens/s); its matrix × matrix kernel reaches
2.7–3.5 TFLOPS. One token at 128 positions takes 5.54 ms with the subgroup kernel: q, k, v 1.19 ms,
output projection 0.53, MLP gate and up 1.84, MLP down 0.75, output scores 0.76.

## Next

The subgroup kernel is right on this GPU but slow at the M4 Pro's settings: 178 tokens/s, against
262 for the fused workgroup kernels. At those settings the per-layer matrices read about 100–125
GB/s and the output scores 219 GB/s. `web/tune.html`, run before the fix (when the answers were
wrong but the memory reads the same), found 4 to 8 rows per subgroup best here: 239 GB/s for
q, k, v, 262 for MLP gate and up and 355 for the output scores. Choosing the settings per GPU
should take this one past the fused kernels.

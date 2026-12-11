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
| 057dca4, NVIDIA settings | 366 / 366 | 129 / 129 | 129 / 129 |
| 7c284d2, second round, with the one-job attention | – | 158 / 158 | 158 / 158 |

## Speed

Decode, tokens per second (`web/bench.html`, 128 new tokens after a 19-token prompt). "Before
tuning" ran with the M4 Pro's subgroup settings; the tuned runs are from commit 7c284d2, two runs at
8 bits (they agreed within 0.5%) and one at 4.

| Setup | RTX 3070 Ti, before tuning | RTX 3070 Ti, tuned | M4 Pro |
| --- | --- | --- | --- |
| One thread per row | 64.4 | 64.4 | 119.9 |
| + queue tokens on the GPU | 91.0 | 91.2 | 151.4 |
| + workgroup matrix kernel | 192.7 | 192.5 | 183.1 |
| + fused kernels | 261.9 | 262.3 | 241.1 |
| + subgroup matrix kernel | 178.4 | 320.1 | 293.7 |
| + attention in one job | – | **344.0–345.6** | **317.8** |
| 4-bit, all of the above | – | **359.0** | **385.9** |

At 8 bits that is 218 GB/s of weights read per token, against 201 on the M4 Pro. The batched prompt
runs 256 tokens in 83 ms (3,100 tokens/s); its matrix × matrix kernel reaches 2.7–3.5 TFLOPS.

## Tuning

The subgroup kernel was tuned on the M4 Pro, where each lane loading about 64 bytes of weights per
step (2 rows of 8-bit weights) is best. This GPU's memory takes longer to answer, so it wants many
more loads in flight. `web/tune.html` measured every setting for each matrix, in all three formats,
and the engine now picks NVIDIA's settings from `adapter.info` (`sgConfig` in `kernels.js`):

- 8 rows per subgroup, one subgroup per workgroup;
- 16 rows for the output scores, and for 4- and 16-bit matrices other than gate+up;
- the two matrices with only 1,024 rows take 4 rows each, or, for MLP down, 8 rows with each
  row's chunks split between 3 subgroups that meet in workgroup memory (a new option, `KS`).

One token at 128 positions, 8-bit, in ms:

| | Before tuning | Tuned |
| --- | --- | --- |
| q, k, v projections | 1.19 | 0.47 |
| output projection | 0.53 | 0.37 |
| MLP gate and up | 1.84 | 0.69 |
| MLP down | 0.75 | 0.46 |
| output scores | 0.76 | 0.41 |
| whole token | 5.54 | 2.87 (with the one-job attention) |

At 4 bits every matrix was as fast or faster after the second round, but the subgroup rung on its
own measured 334 tokens/s, against 340 after the first. The full engine's 359 is from the same run.

## Next

The per-layer matrices now read 170–270 GB/s and the output scores 400. The output projection is
the slowest for its size: 1,024 rows of 2,048 numbers, 13 µs a call. And the time between
dispatches counts for more here: the dispatches add up to 2.68 of the token's 2.87 ms, a 7% gap,
against 0.2% on the M4 Pro (3.18 of 3.19 ms). Fewer, larger dispatches would help this GPU more.

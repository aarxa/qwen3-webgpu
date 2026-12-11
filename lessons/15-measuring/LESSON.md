# Lesson 15: Measuring honestly

## 1. Three questions, and the traps

Every number in RESULTS.md answers one of three questions: how fast is it (tokens per second), where does
the time go (a profile per job), and how close is that to the hardware (implied memory bandwidth). Each has
a trap: timing the CPU instead of the GPU, counting the first run's shader compiles, runs of different
lengths, caches that make a small benchmark look better than the real model, and plain noise. This lesson
is how the code avoids each one.

## 2. GPU timestamp queries

`performance.now()` around a submit measures the CPU: queueing, the wait, and the readback. A **timestamp
query** asks the GPU to write its own clock into a buffer. `_timeOps` (`web/engine/model.js:651`):

```js
const pass = enc.beginComputePass({ timestampWrites: { querySet: qs,
  beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });   // GPU clock at start and end of the pass
for (let r = 0; r < reps; r++) this._encodeOps(pass, list, T);  // the same dispatches, reps times
pass.end();
enc.resolveQuerySet(qs, 0, 2, resolve, 0);                      // two u64 counters, in nanoseconds
enc.copyBufferToBuffer(resolve, 0, staging, 0, 16);             // into a buffer the CPU can map
// ... submit, then mapAsync(staging):
const [a, b] = new BigUint64Array(staging.getMappedRange());
const ms = Number(b - a) / 1e6;
```

The `timestamp-query` feature has to be requested when the device is created (`web/engine/gpu.js:12`).
Without it, `_timeOps` falls back to the wall clock from submit to `onSubmittedWorkDone()`, which includes
the overhead it would rather leave out.

## 3. The profiler: parts and the whole

`profile` (`model.js:609`) takes the dispatch list of one token, groups it by job (every dispatch is
recorded with a job name by `_op`), and times each job on its own and then the whole step. Before each
timing, `_setState` puts the position at `contextLength - 1`, so attention reads a cache of that length
without generating 2,000 tokens first. Each timing is one warm-up pass, then enough repetitions for at
least 3,000 dispatches: at 128 positions, 21 repetitions of the 146-dispatch step and 108 of the 28
attention dispatches.

The parts don't add up to the whole. RESULTS.md section 3, 8-bit at 128 positions: the jobs add up to
3.22 ms, the whole step takes 3.38 ms. A job timed alone repeats the same kind of kernel back to back; in a
real token every dispatch hands over to a different kernel, and those switches cost time. At 4 bits, whose
kernels are shorter, the whole step has run 7 to 10% over its parts in every run so far. A smaller effect:
`advance` runs in the whole step, so over 15 repetitions the context grows by 15 positions. The gap is small
enough that noise can flip it: in an earlier run, whose profiles are still in
`results/raw/before-one-job-attention/bench-bf16.json`
(16-bit weights, 2,000 positions, 32-bit cache), the parts add up to 7.35 ms and the whole to 7.33 ms.

## 4. The decode benchmark

`measure` (`web/engine/measure.js:60-78`) with the settings `web/bench.js` gives it:

- **Fixed prompt:** the 19-token haiku chat prompt from `golden/chat_haiku.json` (`bench.js:43`).
- **EOS ignored:** `stopIds: []`, so every run makes exactly 128 new tokens and runs are comparable.
- **Warm-up:** one 8-token run first. It compiles the pipelines, builds the step lists and allocates the
  cache, none of which belongs in a speed number.
- **Median of 3:** one run slowed by something else on the machine doesn't move the result.
- **Decode only:** tokens/s counts from the first new token to the last,
  `(produced - 1) · 1000 / (now - firstAt)` (`model.js:700`). The prompt's time is reported separately as
  "first token after".

**Implied bandwidth** is weight bytes per token × tokens/s (`bench.js:54`). It leaves out the KV cache and
activations, which is fair at 128 positions but not at 2,000, where a 32-bit cache (459 MB) is 72% as big
as the 8-bit weights. Repeatability (RESULTS.md, "Method"): a second full set of runs landed within 1% on the
fastest setup and within 4% on every rung. GPU timestamps vary less, but they vary: across runs, the whole
8-bit step at 128 positions has measured between 3.35 and 3.71 ms. So the profile tables in RESULTS.md use
runs where the whole step and the sum of its parts agree to within 5% (10% at 4 bits, for the reason above).

**The ladder** (`measure.js:4-44`) switches one idea on per rung, so each speed-up is credited to one idea:

```
rung                          matvec     fused   gpuLoop     (all: KV cache on, 32-bit)
One thread per row            naive      no      no
+ queue tokens on the GPU     naive      no      yes
+ workgroup matrix kernel     fast       no      yes
+ fused kernels               fast       yes     yes
+ subgroup matrix kernel      subgroup   yes     yes
Best kernels, no KV cache     subgroup   yes     no          (32 tokens, shown as a ghost bar)
```

The 16-bit KV cache is not a rung (`measure.js:45-46`): at 128 positions it changes nothing measurable.
Instead `bench.js` profiles 2,000 positions with both cache formats in the same run (`bench.js:89-101`).

## 5. Time to the first token

`measurePrefill(model, ids, lengths)` (`measure.js:83-110`) times prompts of 64, 256 and 1,024 tokens (the
haiku prompt repeated; the content doesn't change the work). For each length it measures one position at a
time and batched, generating one token: one warm-up, then the median of 3 `prefillMs`. `bench.js` prints the
table, stores it as `results.prefill`, and also profiles one prompt batch job by job
(`results.prefillProfile`). How the batched prefill works is lesson 16 (`lessons/16-prefill/LESSON.md`).

## 6. Tuning without flattering caches

`web/tune.js` times the subgroup kernel for every shape and setting. Each shape gets **28 copies** of its
matrix in separate buffers (`tune.js:17-20`), and every repetition walks all 28, like the 28 layers. One
4.5 MB Q/K/V matrix timed over and over would sit in the GPU's caches after the first pass and report a
bandwidth no real token sees; 28 copies are about 125 MB at 8 bits. The output table gets one copy: at
165 MB it can't be cached anyway. Each setting keeps the **minimum** of two 20-repetition runs after a
warm-up (`tune.js:71-72`): for one kernel in isolation, noise only ever adds time. The decode benchmark
uses the **median** because it wants the typical experience of a whole run. Sweeps still differ by a few
percent from run to run, enough to change which thread count wins (lesson 11), so the ones behind
RESULTS.md section 4 are saved in `results/raw/tune-<format>.json`.

The arithmetic peak that lesson 16 compares `matmul` against comes from `web/gpucheck.html?peak`
(`gpucheck.html:28-62`). Every thread runs 8 or 16 independent chains of `vec4` `fma`, so there is always a
multiply-add ready to issue and nothing waits on memory. Four kernel shapes each keep the fastest of 3 runs,
and the best is reported: 6.0 TFLOPS on the M4 Pro. It uses the wall clock, which is fine here: at that
speed a run is 90 to 180 ms of arithmetic, so the submit and the wait add little.

## 7. From the bench page to the explainer page

```
web/bench.html?format=q8            → window.__bench → saved as results/raw/bench-q8.json
web/bench.html?format=q8&profile    → results/raw/bench-q8-profile.json (no ladder)
web/bench.html?format=q8&ab         → results/raw/one-job-attention-q8.json (the last two rungs, alternated)
python3 tools/make_reference.py --device "Apple M4 Pro"   → results/reference.json
web/app.js start()                  → fetches ../results/reference.json and ../results/quant_eval.json
```

`make_reference.py` keeps `bytesPerToken`, `ladder`, `noCache`, `profiles`, `prefill` and `prefillProfile`
for each format (line 31). If a `-profile.json` exists, its profiles and prompt timings replace the full
run's (lines 32-36): newer kernels get re-profiled without re-recording the ladder. When the sixth rung came,
the whole ladder was recorded again instead, so there is no `-profile.json` for now; the runs from before it,
the `-profile.json` files included, are in `results/raw/before-one-job-attention/`. The page labels recorded
numbers "Measured on an Apple M4 Pro" and its own "Measured on this GPU just now".

`?ab` exists because tokens/s drifts over a long session: a second full 8-bit ladder run had one rung 10%
off the first while the last rung agreed to 0.2%. Two rows of one ladder are measured a minute apart; `?ab`
alternates two settings run by run, 9 times each, and profiles them back to back, so both see the same
machine.

## 8. The explainer page

Three files: `web/index.html` (seven numbered sections, from "Run it" to "How it was checked"),
`web/app.js` (state, loading, chat, measurements, the attention view) and `web/charts.js` (a bar chart,
a table view and a tooltip; all text goes in through `textContent`). `setBusy` (`app.js:38`) allows one
long job at a time: loading, generating, measuring or recording.

**Live tokens/s** (`app.js:210-222`). With `gpuLoop` on, tokens arrive in batches of 4, with 3 batches
queued, so the time between two tokens jumps around. While generating, the tile shows a rolling rate over
the last 32 tokens, `(w - 1) · 1000 / (t[n-1] - t[n-w])`; afterwards, the average over the whole answer.
It redraws at most once per frame (`requestAnimationFrame`).

**Switches mid-answer.** The matrix kernel, fusion and the one-job attention apply at once, even
mid-answer; the rest from the next answer (`web/index.html:127`). Why that is safe:

- Each submit encodes its steps from `this.options` at that moment (`_steps`, `model.js:307`), so a change
  lands at the next batch, at most 12 tokens later.
- Every setup computes the same thing in the same buffers (x, the KV cache, the position), and the test
  page checks that every setup gives the same tokens.
- `advance` writes the grid size for both attention versions every token (lesson 12), so either can run next.
  The one-job attention writes the cache in the same layout and format as the others, so a conversation
  can change attention kernels halfway; the test page's 600-token prompt does, at position 300.
- The cache format can't change halfway, so `kv16` is fixed per sequence by `_setState`. `gpuLoop` and
  `kvCache` are read once when `generate` starts (`model.js:687`); `batchPrefill` only affects the prompt.

**Recording attention after the answer** (`app.js:532`). The button works only once an answer exists. It
reruns prompt + answer (up to 512 tokens) through the slower three-kernel attention plus `lensCapture`
(lesson 12). Doing that during the answer would slow the answer and the speed shown next to it.

## 9. Read it, then rebuild it

The finished code: `_timeOps` in `web/engine/model.js:651-680`, about 30 lines. Copy the file somewhere
safe, delete the body, and write it again from section 2. None of the usual checks exercise it, so check it
with the profiler: serve the project root (`python3 -m http.server 8765 --bind 127.0.0.1`) and open
<http://localhost:8765/web/bench.html?format=q8&profile>. Every job should get a time, "sum of the parts"
should come out a little below the whole step, and the 2,000-position, 32-bit-cache profile should land near
the 5.35 ms of RESULTS.md section 3 on the same kind of GPU. "Profile this GPU" on the explainer page uses
the same function.

<details>
<summary>Hints (open only if you're stuck)</summary>

- `device.createQuerySet({ type: "timestamp", count: 2 })`; a 16-byte resolve buffer with
  `QUERY_RESOLVE | COPY_SRC`, and a 16-byte staging buffer with `COPY_DST | MAP_READ`.
- Check `features.has("timestamp-query")`; without it, submit, `await device.queue.onSubmittedWorkDone()`
  and use `performance.now()`.
- Return the total for all repetitions; `profile` divides by `reps`. Destroy the query set and both buffers.

</details>

## 10. Check your understanding

1. Why time with GPU timestamps instead of `performance.now()` around the submit? What would the wall
   clock include?
2. The jobs timed one by one add up to 3.22 ms, the whole step to 3.38 ms. Why less, not more, and when
   can it come out the other way?
3. Why does `tune.js` use 28 copies of each matrix? What would one copy report, and why is that wrong?
4. The decode benchmark keeps the median of 3 runs; the tuner keeps the minimum of 2. Why the difference?
5. Switching the matrix kernel mid-answer is safe; switching the KV cache format is not. Why?

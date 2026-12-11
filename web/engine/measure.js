// The optimization ladder: the same engine with each speed-up switched on in turn, so every rung
// adds exactly one idea. Used by bench.html and by the explainer page's "measure on this GPU".

export const LADDER = [
  {
    key: "naive",
    name: "One thread per row",
    detail: "Each GPU thread computes one output of a matrix × vector product on its own, and the CPU waits for every token before queueing the next.",
    opts: { matvec: "naive", fused: false, gpuLoop: false, kvCache: true, kv16: false, shortAttn: false },
  },
  {
    key: "loop",
    name: "+ queue tokens on the GPU",
    detail: "The position counter and the chosen token stay on the GPU, so 12 tokens are queued at a time and the GPU never waits for the CPU.",
    opts: { matvec: "naive", fused: false, gpuLoop: true, kvCache: true, kv16: false, shortAttn: false },
  },
  {
    key: "tiled",
    name: "+ workgroup matrix kernel",
    detail: "A team of 32 to 64 threads shares each row: wide 16-byte loads, the input vector staged in on-chip memory, a tree sum at the end.",
    opts: { matvec: "fast", fused: false, gpuLoop: true, kvCache: true, kv16: false, shortAttn: false },
  },
  {
    key: "fused",
    name: "+ fused kernels",
    detail: "Norms, residual adds, SiLU and RoPE folded into their neighbours; attention split into chunks so every core has work. Less than half as many dispatches per token.",
    opts: { matvec: "fast", fused: true, gpuLoop: true, kvCache: true, kv16: false, shortAttn: false },
  },
  {
    key: "subgroup",
    name: "+ subgroup matrix kernel",
    detail: "32 lanes own a few whole rows and add up with one subgroupAdd: no on-chip memory, no barriers, more loads in flight. Rows per lane tuned per shape.",
    opts: { matvec: "subgroup", fused: true, gpuLoop: true, kvCache: true, kv16: false, shortAttn: false },
    needsSubgroups: true,
  },
  {
    key: "short",
    name: "+ one-job attention",
    detail: "While the conversation is under 1,024 positions, a layer's q/k norms, RoPE, cache write and attention run as one dispatch instead of three: 56 fewer GPU jobs per token.",
    opts: { matvec: "subgroup", fused: true, gpuLoop: true, kvCache: true, kv16: false, shortAttn: true },
    needsSubgroups: true,
    needsShortAttn: true,
  },
];
// The 16-bit KV cache isn't a rung: at the ladder's short context it changes nothing measurable.
// Its effect shows in the profile at 2,000 positions (bench.js profiles both cache formats there).

export const NO_CACHE = {
  key: "nocache",
  name: "Best kernels, no KV cache",
  detail: "Every new token reruns the whole conversation from the first word.",
  opts: { matvec: "subgroup", fused: true, gpuLoop: false, kvCache: false, kv16: true },
};

export function ladderFor(model) {
  return LADDER.filter((r) => (!r.needsSubgroups || model.hasSubgroups) && (!r.needsShortAttn || model.hasShortAttn));
}

// Decode speed with the given options: median of `runs` runs of `tokens` new tokens (EOS ignored).
export async function measure(model, promptIds, opts, { tokens = 64, runs = 3, signal } = {}) {
  const saved = { ...model.options };
  model.setOptions(opts);
  try {
    for await (const _ of model.generate(promptIds, { maxNewTokens: 8, stopIds: [], signal })); // warm-up
    const speeds = [], prefills = [];
    for (let r = 0; r < runs; r++) {
      let last;
      for await (const t of model.generate(promptIds, { maxNewTokens: tokens, stopIds: [], signal })) last = t;
      if (!last) break;
      speeds.push(last.tokensPerSecond);
      prefills.push(last.prefillMs);
    }
    const median = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
    return { tokensPerSecond: median(speeds), prefillMs: median(prefills), tokens };
  } finally {
    model.setOptions(saved);
  }
}

// Prompt speed: time from handing over a prompt of n tokens to getting the first new token back,
// with the prompt run one position at a time and in batches. Median of `runs` after a warm-up.
// The prompt is `ids` repeated to length n (the content doesn't change the amount of work).
export async function measurePrefill(model, ids, lengths = [64, 256, 1024], { runs = 3, signal } = {}) {
  const saved = { ...model.options };
  const median = (a) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
  const time = async (prompt, batchPrefill) => {
    model.setOptions({ batchPrefill });
    const once = async () => {
      let first;
      for await (const t of model.generate(prompt, { maxNewTokens: 1, stopIds: [], signal })) first = t;
      return first.prefillMs;
    };
    await once(); // warm-up
    const ms = [];
    for (let r = 0; r < runs; r++) ms.push(await once());
    return median(ms);
  };
  const out = [];
  try {
    for (const n of lengths) {
      const prompt = Array.from({ length: n }, (_, i) => ids[i % ids.length]);
      const serialMs = await time(prompt, false);
      const batchedMs = model.hasSubgroups ? await time(prompt, true) : null;
      out.push({ tokens: n, serialMs, batchedMs });
    }
  } finally {
    model.setOptions(saved);
  }
  return out;
}

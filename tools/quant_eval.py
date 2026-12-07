"""How much do smaller weights change the model's answers? Compares each format with the 16-bit model.

    python3 tools/quant_eval.py            # the shipped formats plus a few alternatives
    python3 tools/quant_eval.py --quick    # only the shipped formats (q8, q4)

For every prompt position of the answer-key prompts it measures:
  top-1 agreement: how often the smaller model's best next token is the same as the 16-bit model's
  KL divergence:   how far apart the two next-token probability distributions are (0 = identical)
and how many greedy tokens match before the first difference (out of 40, per prompt).

Results are written to results/quant_eval.json for the explainer page.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ref.model import Qwen3  # noqa: E402
from ref.quant import FORMATS, MATRIX_SUFFIXES, dequantize, quantize  # noqa: E402
from ref.weights import load_safetensors  # noqa: E402

CASES = ["chat_capital", "chat_haiku", "raw_fox", "chat_long"]
EMBED = "model.embed_tokens.weight"

# (label, layer bits, embedding/output bits, search for the best scale?)
VARIANTS = [
    ("q8 (shipped)", FORMATS["q8"]["layer_bits"], FORMATS["q8"]["embed_bits"], True),
    ("q4 (shipped)", FORMATS["q4"]["layer_bits"], FORMATS["q4"]["embed_bits"], True),
    ("q4, plain rounding", 4, 8, False),
    ("q4, 4-bit output table too", 4, 4, True),
]


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def rounded(weights, layer_bits, embed_bits, search):
    out = dict(weights)
    for name, t in weights.items():
        if name.endswith(MATRIX_SUFFIXES):
            out[name] = dequantize(*quantize(t, layer_bits, search=search))
        elif name == EMBED:
            out[name] = dequantize(*quantize(t, embed_bits, search=search))
    return out


def main():
    quick = "--quick" in sys.argv
    base_w = load_safetensors(ROOT / "models/Qwen3-0.6B/model.safetensors")
    base_w.pop("lm_head.weight")  # same numbers as the embedding table
    goldens = [json.loads((ROOT / f"golden/{c}.json").read_text()) for c in CASES]
    base = Qwen3(weights=base_w)
    ref_logits = [base.forward(g["prompt_ids"], base.new_cache()) for g in goldens]
    ref_greedy = [base.generate(g["prompt_ids"], 40) for g in goldens]

    rows = []
    print(f"{'format':<30}{'bits/weight':>12}{'top-1 agree':>13}{'mean KL':>10}   greedy match")
    for label, lb, eb, search in VARIANTS[:2] if quick else VARIANTS:
        model = Qwen3(weights=rounded(base_w, lb, eb, search))
        agree = total = 0
        kls, matched = [], []
        for g, rl, rg in zip(goldens, ref_logits, ref_greedy):
            ql = model.forward(g["prompt_ids"], model.new_cache())
            agree += int(np.sum(ql.argmax(-1) == rl.argmax(-1)))
            total += len(rl)
            p, lq = log_softmax(rl.astype(np.float64)), log_softmax(ql.astype(np.float64))
            kls.append(np.sum(np.exp(p) * (p - lq), axis=-1))
            got = model.generate(g["prompt_ids"], 40)
            same = 0
            while same < min(len(got), len(rg)) and got[same] == rg[same]:
                same += 1
            matched.append([same, len(rg)])
        bits = lb + 16 / 32  # one 16-bit scale per 32 weights
        kl = float(np.mean(np.concatenate(kls)))
        rows.append({"format": label, "layerBits": lb, "embedBits": eb, "scaleSearch": search,
                     "bitsPerWeight": bits, "top1": agree / total, "kl": kl, "greedy": matched})
        greedy = " ".join(f"{a}/{b}" for a, b in matched)
        print(f"{label:<30}{bits:>12.2f}{agree / total:>13.1%}{kl:>10.4f}   {greedy}", flush=True)

    out = ROOT / "results/quant_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"positions": total, "rows": rows}, indent=1))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

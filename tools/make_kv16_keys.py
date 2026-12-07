"""Answer keys for the GPU engine's 16-bit KV cache.

    python3 tools/make_kv16_keys.py            # bf16, q8 and q4
    python3 tools/make_kv16_keys.py q8

The NumPy model runs with the same weights as each format and its KV cache rounded to float16, so
the GPU's 16-bit cache can be held to an answer key with the same rounding. web/test.js checks the
first layer tightly (closer to this key than to the 32-bit one), every layer within a relative
error of 3e-3, and the same greedy tokens. Writes golden/kv16/<fmt>/<case>.json + .bin.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ref.model import Qwen3  # noqa: E402
from ref.quant import quantized_weights  # noqa: E402
from ref.weights import load_safetensors  # noqa: E402

SRC = ROOT / "models" / "Qwen3-0.6B"
CASES = ["chat_capital", "chat_haiku", "raw_fox", "chat_long"]


def answer_key(fmt, weights):
    model = Qwen3(weights=weights, kv16=True)
    gdir = ROOT / "golden" / "kv16" / fmt
    gdir.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        g = json.loads((ROOT / "golden" / f"{case}.json").read_text())
        g32 = g if fmt == "bf16" else json.loads((ROOT / "golden" / fmt / f"{case}.json").read_text())
        cap = {}
        logits = model.forward(g["prompt_ids"], model.new_cache(), capture=cap)
        layers = np.stack([x[-1] for x in cap["layers"]]).astype(np.float32)
        greedy = model.generate(g["prompt_ids"], max_new_tokens=len(g["greedy_ids"]))
        arrays = {}
        for name, arr in [("layers_last", layers), ("last_logits", logits[-1].astype(np.float32))]:
            file = f"{case}.{name}.bin"
            arr.tofile(gdir / file)
            arrays[name] = {"file": f"kv16/{fmt}/{file}", "shape": list(arr.shape)}
        top5 = np.argsort(-logits, axis=-1)[:, :5].tolist()
        rec = {"case": case, "prompt_ids": g["prompt_ids"], "greedy_ids": greedy, "top5_ids": top5, "arrays": arrays}
        (gdir / f"{case}.json").write_text(json.dumps(rec))
        match = next((i for i, (a, b) in enumerate(zip(greedy, g32["greedy_ids"])) if a != b), min(len(greedy), len(g32["greedy_ids"])))
        print(f"  {fmt} {case}: same greedy tokens as with a 32-bit cache for the first {match} of {len(g32['greedy_ids'])}", flush=True)
    print(f"{fmt}: answer key written to golden/kv16/{fmt}/")


def main():
    fmts = sys.argv[1:] or ["bf16", "q8", "q4"]
    w = load_safetensors(SRC / "model.safetensors")
    for fmt in fmts:
        answer_key(fmt, w if fmt == "bf16" else quantized_weights(w, fmt))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Lesson 08: the whole model."""
import numpy as np
from _common import CASES, check, close, finish, golden, need_golden, weights

from ref.model import Qwen3

need_golden()
print("Lesson 08: the whole model\n")
model = Qwen3(weights=weights())
EOS = (151645, 151643)

for case in CASES:
    g = golden(case)
    cap = {}
    logits = model.forward(g["prompt_ids"], model.new_cache(), capture=cap)

    def layer0(cap=cap, g=g):
        return close(cap["layers"][0], g["a"]["layer0"], what="layer 0")
    check(f"{case}: layer 0 output", layer0)

    def all_layers(cap=cap, g=g):
        worst = max(float(np.max(np.abs(cap["layers"][i][-1] - g["a"]["layers_last"][i]))
                        / np.max(np.abs(g["a"]["layers_last"][i]))) for i in range(len(cap["layers"])))
        assert worst < 1e-3, f"worst layer relative error {worst:.1e}"
        return f"worst of 28 layers: relative error {worst:.1e}"
    check(f"{case}: all 28 layer outputs", all_layers)

    def scores(logits=logits, g=g):
        top = np.argmax(logits, axis=-1).tolist()
        want = [row[0] for row in g["top5_ids"]]
        assert top == want, f"best token differs at positions {[i for i, (a, b) in enumerate(zip(top, want)) if a != b]}"
        return close(logits[-1], g["a"]["last_logits"], rel=1e-3, what="last scores") + f", top token right at all {len(top)} positions"
    check(f"{case}: scores for every prompt position", scores)

    def greedy(g=g):
        want = [t for t in g["greedy_ids"] if t not in EOS]
        got = model.generate(g["prompt_ids"], max_new_tokens=len(g["greedy_ids"]))
        if got != want:
            i = next(i for i, (a, b) in enumerate(zip(got + [-1], want + [-1])) if a != b)
            margin = g["greedy_margins"][i]
            assert margin < 1e-3, f"generated text differs at token {i} (HF's top-2 gap there: {margin:.4f})"
            return f"same up to token {i}, where HF's top two scores are a near-tie ({margin:.1e})"
        return f"{len(got)} tokens identical"
    check(f"{case}: greedy generation matches token for token", greedy)
finish("08")

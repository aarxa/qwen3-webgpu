#!/usr/bin/env python3
"""The whole model on one question: shapes, the residual stream, the scores, and every greedy step.

Run from the project folder:
    python3 lessons/08-model/trace.py
    python3 lessons/08-model/trace.py "Name three primary colors."
"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ref.layers import softmax  # noqa: E402
from ref.model import Qwen3  # noqa: E402
from ref.tokenizer import chat_prompt, load_tokenizer  # noqa: E402

STOP = (151645, 151643)
question = " ".join(sys.argv[1:]) or "What is the capital of France? Answer in one sentence."
tok = load_tokenizer()
show = lambda t: repr(tok.decode([t], skip_special_tokens=False))  # noqa: E731
ids = tok.encode(chat_prompt([{"role": "user", "content": question}])).ids

t0 = time.time()
model = Qwen3()
print(f"STEP 1: load the weights ({time.time() - t0:.1f} s)")
E, head = model.w["model.embed_tokens.weight"], model.lm_head
print(f"  output table {head.shape}; identical to the embedding table: {np.array_equal(head, E)}")

print(f"\nSTEP 2: prefill: all {len(ids)} prompt tokens in one call")
cache, cap = model.new_cache(), {}
t0 = time.time()
logits = model.forward(ids, cache, capture=cap)
t_prefill = time.time() - t0
print(f"  embedding {cap['embed'].shape} -> 28 layers, each {cap['layers'][0].shape}"
      f" -> final norm {cap['final_norm'].shape} -> scores {logits.shape}")
print(f"  took {t_prefill:.3f} s; the cache now holds {cache.length} positions per layer, k {cache.k[0].shape}")

print("\nSTEP 3: the residual stream for the last prompt token, layer by layer (RMS)")
rms = [float(np.sqrt(np.mean(cap["embed"][-1] ** 2)))] + [float(np.sqrt(np.mean(x[-1] ** 2))) for x in cap["layers"]]
print("  embedding " + f"{rms[0]:.3f}")
for start in range(0, 28, 7):
    print("  " + "  ".join(f"L{i:<2} {rms[i + 1]:6.2f}" for i in range(start, start + 7)))

print("\nSTEP 4: scores at the last position: final norm, then a dot product with every table row")
last = logits[-1]
x = cap["final_norm"][-1]
top = np.argsort(-last)[:5]
probs = softmax(last)
for t in top:
    print(f"  {show(int(t)):14} id {int(t):>6}  score {last[t]:6.2f}  (= row·x {float(E[t] @ x):6.2f})  probability {probs[t]:.3f}")

print("\nSTEP 5: greedy decoding, one token per call")
print(f"  {'step':>4}  {'fed in':14} {'picked':14} {'score':>6}  {'runner-up':14} {'score':>6}  {'gap':>5}  {'ms':>5}")
out, step, fed, ms = [], 0, "(prompt)", t_prefill * 1000
while True:
    a, b = np.argsort(-last)[:2]
    print(f"  {step:>4}  {fed:14} {show(int(a)):14} {last[a]:6.2f}  {show(int(b)):14} {last[b]:6.2f}"
          f"  {last[a] - last[b]:5.2f}  {ms:5.0f}")
    if int(a) in STOP or len(out) >= 60:
        break
    out.append(int(a))
    step, fed = step + 1, show(int(a))
    t0 = time.time()
    last = model.forward([int(a)], cache)[-1]
    ms = (time.time() - t0) * 1000
print(f"\n  answer: {tok.decode(out)!r}")
print(f"  {len(out)} tokens; the cache ended with {cache.length} positions ({len(ids)} prompt + {len(out)} generated)")

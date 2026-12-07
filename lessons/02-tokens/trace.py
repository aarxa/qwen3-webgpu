#!/usr/bin/env python3
"""Follow one chat message from text to token ids to vectors, printing every step.

Run from the project folder:
    python3 lessons/02-tokens/trace.py
    python3 lessons/02-tokens/trace.py "Why is the sky blue?"
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ref.tokenizer import chat_prompt, embed, load_tokenizer  # noqa: E402
from ref.weights import load_safetensors  # noqa: E402

question = " ".join(sys.argv[1:]) or "What is the capital of France? Answer in one sentence."
tok = load_tokenizer()
FIRST_SPECIAL = 151643  # ids from here up are the 26 special tokens

print("STEP 1: wrap the message in the chat template")
text = chat_prompt([{"role": "user", "content": question}])
print(f"  {text!r}")

print("\nSTEP 2: pre-tokenize: a regex cuts the message into chunks (Ġ = space, Ċ = newline)")
chunks = [c for c, _ in tok.pre_tokenizer.pre_tokenize_str(question)]
print("  " + "  ".join(chunks))

print("\nSTEP 3: BPE turns each chunk into one or more tokens; special tokens are matched first")
enc = tok.encode(text)
print(f"  {len(enc.ids)} tokens")
print(f"  {'pos':>4}  {'id':>6}  piece")
for i, (t, piece) in enumerate(zip(enc.ids, enc.tokens)):
    note = "   <- special token" if t >= FIRST_SPECIAL else ""
    print(f"  {i:>4}  {t:>6}  {piece}{note}")

print("\nSTEP 4: small changes give different tokens")
for s in ["Paris", " Paris", "paris", " unbelievable", "unbelievable", "2026"]:
    e = tok.encode(s)
    print(f"  {s!r:16} ids {e.ids}  pieces {e.tokens}")

print("\nSTEP 5: decoding goes back to text")
print(f"  all tokens:              {tok.decode(enc.ids, skip_special_tokens=False)!r}")
print(f"  skipping special tokens: {tok.decode(enc.ids)!r}")
print("  (<think> and </think> stay: tokenizer.json doesn't flag them as 'special' for decoding)")

print("\nSTEP 6: the embedding lookup picks one row of the table per token")
table = load_safetensors(ROOT / "models" / "Qwen3-0.6B" / "model.safetensors")["model.embed_tokens.weight"]
x = embed(np.array(enc.ids), table)
print(f"  table shape {table.shape}, result shape {x.shape}")
for i in [0, 3, len(enc.ids) - 1]:
    t = enc.ids[i]
    first = ", ".join(f"{v:+.4f}" for v in x[i, :4])
    rms = float(np.sqrt(np.mean(x[i] * x[i])))
    print(f"  pos {i:>2}, id {t:>6} {enc.tokens[i]!r:16} row starts [{first}, ...]  RMS {rms:.4f}")
same = all(np.array_equal(x[i], table[t]) for i, t in enumerate(enc.ids))
print(f"  every result row is exactly the table row: {same}")

print("\nSTEP 7: the table has more rows than the tokenizer has ids")
n_ids = tok.get_vocab_size(with_added_tokens=True)
print(f"  {table.shape[0]} rows, {n_ids} ids: {table.shape[0] - n_ids} padding rows that text never reaches")

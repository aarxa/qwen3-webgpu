#!/usr/bin/env python3
"""Lesson 02: tokens and embeddings."""
import numpy as np
from _common import CASES, check, finish, golden, need_golden, weights

from ref.tokenizer import chat_prompt, embed, load_tokenizer

need_golden()
print("Lesson 02: text to tokens to vectors\n")
tok = load_tokenizer()

for case in CASES:
    g = golden(case)

    def same_ids(g=g):
        text = chat_prompt([{"role": "user", "content": g["text"]}]) if g["kind"] == "chat" else g["text"]
        assert text == g["prompt"], f"prompt text differs:\n{text!r}\nexpected\n{g['prompt']!r}"
        ids = tok.encode(text).ids
        assert ids == g["prompt_ids"], f"ids differ: {ids[:12]}... expected {g['prompt_ids'][:12]}..."
        return f"{len(ids)} tokens"
    check(f"{case}: same prompt text and token ids as Hugging Face", same_ids)

def lookup():
    g = golden("raw_fox")
    got = embed(np.array(g["prompt_ids"]), weights()["model.embed_tokens.weight"])
    assert np.array_equal(got, g["a"]["embed"]), "embedding rows differ"
    return "exact"
check("embedding lookup matches exactly", lookup)
finish("02")

#!/usr/bin/env python3
"""Lesson 06: attention with a KV cache."""
import numpy as np
from _common import check, close, config, finish, golden, need_golden

from ref.layers import KVCache, attention

need_golden()
print("Lesson 06: attention with a KV cache\n")
g, c = golden("chat_long"), config()
T = len(g["prompt_ids"])
q, k, v = g["a"]["q_rope"], g["a"]["k_rope"], g["a"]["v"].reshape(T, c["num_key_value_heads"], c["head_dim"])

def all_at_once():
    return close(attention(q, k, v), g["a"]["attn"])
check(f"attention over the whole {T}-token prompt matches Hugging Face", all_at_once)

def one_at_a_time():
    cache = KVCache(1)
    rows = []
    for t in range(T):
        k_all, v_all = cache.append(0, k[t:t + 1], v[t:t + 1])
        rows.append(attention(q[t:t + 1], k_all, v_all))
    return close(np.concatenate(rows), g["a"]["attn"])
check("feeding tokens one at a time through the KV cache gives the same answer", one_at_a_time)

def first_token_copies_v():
    out = attention(q[:1], k[:1], v[:1]).reshape(c["num_attention_heads"], c["head_dim"])
    want = np.repeat(v[0], c["num_attention_heads"] // c["num_key_value_heads"], axis=0)
    assert np.allclose(out, want, atol=1e-6)
    return "with only itself to look at, a token's output is its own v"
check("the first token can only attend to itself", first_token_copies_v)
finish("06")

"""The whole Qwen3 model in NumPy (lesson 08). Slow, simple, and the answer key for the GPU engine.

    python3 -m ref.model "Why is the sky blue?"
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .layers import KVCache, apply_rope, attention, linear, mlp, rms_norm, rope_tables
from .weights import load_safetensors

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "Qwen3-0.6B"


class Qwen3:
    def __init__(self, model_dir=DEFAULT_MODEL, weights=None, kv16=False):
        model_dir = Path(model_dir)
        self.kv16 = kv16  # round the KV cache to float16 (the GPU engine's 16-bit cache)
        self.cfg = json.loads((model_dir / "config.json").read_text())
        self.w = weights if weights is not None else load_safetensors(model_dir / "model.safetensors")
        c = self.cfg
        self.n_layers = c["num_hidden_layers"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps = c["rms_norm_eps"]
        # Qwen3-0.6B ties its input and output tables: the same 151,936 × 1,024 matrix turns
        # token ids into vectors at the start and vectors back into scores at the end.
        self.lm_head = self.w.get("lm_head.weight", self.w["model.embed_tokens.weight"])

    def new_cache(self):
        return KVCache(self.n_layers, round16=self.kv16)

    def forward(self, tokens, cache, capture=None):
        """Run the newest tokens through the model. Returns scores (logits): [T, vocab].

        cache holds everything from earlier calls, so a prompt can be fed all at once and then
        generated tokens one at a time. capture, if a dict, collects intermediate values (used
        by the checkers and to debug the GPU engine).
        """
        w, eps = self.w, self.eps
        T = len(tokens)
        positions = np.arange(cache.length, cache.length + T)
        cos, sin = rope_tables(self.hd, self.cfg["rope_theta"], positions)

        x = w["model.embed_tokens.weight"][np.asarray(tokens)]                 # [T, H]
        if capture is not None:
            capture["embed"] = x.copy()

        for i in range(self.n_layers):
            p = f"model.layers.{i}."
            # Attention block
            h = rms_norm(x, w[p + "input_layernorm.weight"], eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"]).reshape(T, self.nh, self.hd)
            k = linear(h, w[p + "self_attn.k_proj.weight"]).reshape(T, self.nkv, self.hd)
            v = linear(h, w[p + "self_attn.v_proj.weight"]).reshape(T, self.nkv, self.hd)
            q = rms_norm(q, w[p + "self_attn.q_norm.weight"], eps)     # Qwen3 normalizes each head
            k = rms_norm(k, w[p + "self_attn.k_norm.weight"], eps)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            k_all, v_all = cache.append(i, k, v)
            a = attention(q, k_all, v_all)
            o = linear(a, w[p + "self_attn.o_proj.weight"])
            x = x + o
            # MLP block
            h2 = rms_norm(x, w[p + "post_attention_layernorm.weight"], eps)
            m = mlp(h2, w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"], w[p + "mlp.down_proj.weight"])
            x = x + m

            if capture is not None:
                if i == 0:
                    capture.update(norm1=h, q=q, k=k, v=v, attn=a, o=o, norm2=h2, mlp=m)
                capture.setdefault("layers", []).append(x.copy())

        cache.length += T
        x = rms_norm(x, w["model.norm.weight"], eps)
        if capture is not None:
            capture["final_norm"] = x.copy()
        return linear(x, self.lm_head)                                         # [T, vocab]

    def generate(self, prompt_ids, max_new_tokens=50, stop_ids=(151645, 151643), on_token=None):
        """Greedy decoding: always pick the highest-scoring token."""
        cache = self.new_cache()
        logits = self.forward(prompt_ids, cache)   # the whole prompt in one pass ("prefill")
        out = []
        for _ in range(max_new_tokens):
            next_id = int(np.argmax(logits[-1]))
            if next_id in stop_ids:
                break
            out.append(next_id)
            if on_token:
                on_token(next_id)
            logits = self.forward([next_id], cache)  # one new token at a time ("decode")
        return out


def main():
    from .tokenizer import chat_prompt, load_tokenizer

    question = " ".join(sys.argv[1:]) or "Why is the sky blue? Answer in two sentences."
    tok = load_tokenizer()
    ids = tok.encode(chat_prompt([{"role": "user", "content": question}])).ids
    t0 = time.time()
    model = Qwen3()
    print(f"loaded in {time.time() - t0:.1f} s; prompt is {len(ids)} tokens\n")
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=80,
                         on_token=lambda t: print(tok.decode([t]), end="", flush=True))
    dt = time.time() - t0
    print(f"\n\n{len(out)} tokens in {dt:.1f} s ({len(out) / dt:.1f} tokens/s, NumPy on the CPU)")


if __name__ == "__main__":
    main()

"""Record what Hugging Face's own Qwen3 code computes, as the answer key for both engines.

Needs torch and transformers (any Python environment that has both):

    python3 tools/make_golden.py

Writes golden/<case>.json plus float32 .bin files for the bigger arrays. Everything runs in
float32 on the CPU so the NumPy reference can be compared closely.
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "Qwen3-0.6B"
OUT = ROOT / "golden"

LONG_TEXT = (
    "The Grand Tour dataset was recorded by a four-legged robot walking through forests, caves, "
    "construction sites and city streets across Switzerland. Each mission carries lidar scans, "
    "stereo and high-dynamic-range camera images, inertial measurements and precise ground-truth "
    "positions. Researchers use it to test how well mapping and localization methods hold up when "
    "the ground is uneven, the light changes quickly, and the robot shakes with every step. "
    "Because the sensors are calibrated together and timestamped carefully, the data also lets "
    "people compare one sensor against another, for example checking depth from stereo cameras "
    "against lidar returns at the same instant."
)

CASES = [
    ("chat_capital", "chat", "What is the capital of France? Answer in one sentence.", 40),
    ("chat_haiku", "chat", "Write a haiku about GPUs.", 40),
    ("raw_fox", "raw", "The quick brown fox jumps over the lazy dog. The quick brown", 30),
    ("chat_long", "chat", LONG_TEXT + "\n\nSummarize the paragraph above in one sentence.", 60),
]


def save_array(name, case, arr, index):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    file = f"{case}.{name}.bin"
    arr.tofile(OUT / file)
    index[name] = {"file": file, "shape": list(arr.shape)}


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    layers = model.model.layers
    eos = {151645, 151643}

    for case, kind, text, n_new in CASES:
        if kind == "chat":
            prompt = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
        else:
            prompt = text
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids])
        T = len(ids)

        # Hooks record intermediate values during the prompt pass.
        cap, hooks = {}, []

        def keep(name):
            def hook(_m, _inp, out):
                cap[name] = (out[0] if isinstance(out, tuple) else out).detach()
            return hook

        a0 = layers[0].self_attn
        hooks.append(model.model.embed_tokens.register_forward_hook(keep("embed")))
        hooks.append(layers[0].input_layernorm.register_forward_hook(keep("norm1")))
        hooks.append(a0.q_proj.register_forward_hook(keep("q_proj")))
        hooks.append(a0.k_proj.register_forward_hook(keep("k_proj")))
        hooks.append(a0.v_proj.register_forward_hook(keep("v")))
        hooks.append(a0.q_norm.register_forward_hook(keep("q_norm")))
        hooks.append(a0.k_norm.register_forward_hook(keep("k_norm")))
        hooks.append(a0.o_proj.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("attn", inp[0].detach())))
        hooks.append(a0.o_proj.register_forward_hook(keep("o")))
        hooks.append(layers[0].post_attention_layernorm.register_forward_hook(keep("norm2")))
        hooks.append(layers[0].mlp.register_forward_hook(keep("mlp")))
        for i, layer in enumerate(layers):
            hooks.append(layer.register_forward_hook(keep(f"layer{i}")))
        hooks.append(model.model.norm.register_forward_hook(keep("final_norm")))

        with torch.no_grad():
            out = model(input_ids=x, use_cache=True)
        for h in hooks:
            h.remove()

        # Rotary embedding applied to layer 0's normalized q and k, using HF's own functions.
        pos = torch.arange(T)[None]
        cos, sin = model.model.rotary_emb(cap["q_norm"], pos)
        q_rope, k_rope = apply_rotary_pos_emb(cap["q_norm"].transpose(1, 2), cap["k_norm"].transpose(1, 2), cos, sin)

        logits = out.logits[0]                                  # [T, vocab]
        top = torch.topk(logits, 5, dim=-1)

        # Greedy continuation, recording the gap between the best two scores at each step.
        past = out.past_key_values
        last = logits[-1]
        greedy, margins = [], []
        with torch.no_grad():
            for _ in range(n_new):
                v2, i2 = torch.topk(last, 2)
                nxt = int(i2[0])
                margins.append(float(v2[0] - v2[1]))
                if nxt in eos:
                    greedy.append(nxt)
                    break
                greedy.append(nxt)
                step = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
                past, last = step.past_key_values, step.logits[0, -1]

        arrays = {}
        save_array("last_logits", case, logits[-1].numpy(), arrays)
        save_array("layers_last", case, torch.stack([cap[f"layer{i}"][0, -1] for i in range(len(layers))]).numpy(), arrays)
        save_array("final_norm_last", case, cap["final_norm"][0, -1].numpy(), arrays)
        for name, val in [("embed", cap["embed"][0]), ("norm1", cap["norm1"][0]), ("q_proj", cap["q_proj"][0]),
                          ("k_proj", cap["k_proj"][0]), ("v", cap["v"][0]), ("q_norm", cap["q_norm"][0]),
                          ("k_norm", cap["k_norm"][0]), ("q_rope", q_rope[0].transpose(0, 1)),
                          ("k_rope", k_rope[0].transpose(0, 1)), ("attn", cap["attn"][0]), ("o", cap["o"][0]),
                          ("norm2", cap["norm2"][0]), ("mlp", cap["mlp"][0]), ("layer0", cap["layer0"][0])]:
            save_array(name, case, val.numpy(), arrays)

        record = {
            "case": case, "kind": kind, "text": text, "prompt": prompt, "prompt_ids": ids,
            "greedy_ids": greedy, "greedy_margins": margins, "greedy_text": tok.decode(greedy),
            "top5_ids": top.indices.tolist(), "top5_vals": top.values.tolist(),
            "arrays": arrays,
        }
        (OUT / f"{case}.json").write_text(json.dumps(record))
        print(f"{case}: {T} prompt tokens, {len(greedy)} generated: {tok.decode(greedy)!r}")


if __name__ == "__main__":
    main()

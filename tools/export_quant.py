"""Write the engine's 8-bit and 4-bit model files, plus answer keys for testing them.

    python3 tools/export_quant.py            # both formats
    python3 tools/export_quant.py q8

For each format it writes:
  models/Qwen3-0.6B-<fmt>/manifest.json   sizes and layout
  models/Qwen3-0.6B-<fmt>/weights.bin     every GPU buffer's bytes, in manifest order
  golden/<fmt>/<case>.json + .bin         what the NumPy model computes with exactly these rounded
                                          weights: the GPU must match it as closely as it matches
                                          Hugging Face at 16 bits
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ref.model import Qwen3  # noqa: E402
from ref.quant import FORMATS, GROUP, dequantize, pack, quantize  # noqa: E402
from ref.weights import load_safetensors  # noqa: E402

SRC = ROOT / "models" / "Qwen3-0.6B"
CASES = ["chat_capital", "chat_haiku", "raw_fox", "chat_long"]


def bf16_bytes(t):
    """float32 values that came from bf16 → the original 2-byte bf16 values."""
    return (t.astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()


def export(fmt, w, cfg):
    spec = FORMATS[fmt]
    lb, eb = spec["layer_bits"], spec["embed_bits"]
    out = ROOT / "models" / f"Qwen3-0.6B-{fmt}"
    out.mkdir(exist_ok=True)
    buffers, chunks = [], []
    deq = dict(w)
    bytes_per_token = 0

    def add(key, data):
        assert len(data) % 4 == 0, key
        buffers.append({"key": key, "size": len(data)})
        chunks.append(data)

    def matrix(key, names, bits):
        nonlocal bytes_per_token
        qs, ss = [], []
        for n in names:
            q, s = quantize(w[n], bits)
            deq[n] = dequantize(q, s)
            qs.append(q)
            ss.append(s)
        q, s = np.concatenate(qs), np.concatenate(ss)
        qb, sb = pack(q, bits), s.astype("<f2").tobytes()
        add(key + ".q", qb)
        add(key + ".s", sb)
        return len(qb) + len(sb)

    emb_bytes = matrix("embed", ["model.embed_tokens.weight"], eb)
    deq["lm_head.weight"] = deq["model.embed_tokens.weight"]
    bytes_per_token += emb_bytes          # the output table is read in full every token
    add("final_norm", bf16_bytes(w["model.norm.weight"]))
    for i in range(cfg["num_hidden_layers"]):
        p, L = f"model.layers.{i}.", f"L{i}."
        bytes_per_token += matrix(L + "qkv", [p + f"self_attn.{x}_proj.weight" for x in "qkv"], lb)
        bytes_per_token += matrix(L + "o", [p + "self_attn.o_proj.weight"], lb)
        bytes_per_token += matrix(L + "gateup", [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"], lb)
        bytes_per_token += matrix(L + "down", [p + "mlp.down_proj.weight"], lb)
        add(L + "q_norm", bf16_bytes(w[p + "self_attn.q_norm.weight"]))
        add(L + "k_norm", bf16_bytes(w[p + "self_attn.k_norm.weight"]))
        add(L + "norm1", bf16_bytes(w[p + "input_layernorm.weight"]))
        add(L + "norm2", bf16_bytes(w[p + "post_attention_layernorm.weight"]))

    with open(out / "weights.bin", "wb") as f:
        for c in chunks:
            f.write(c)
    manifest = {
        "format": fmt, "layerBits": lb, "embedBits": eb, "group": GROUP,
        "bytesPerToken": bytes_per_token, "buffers": buffers,
        "totalBytes": sum(b["size"] for b in buffers),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{fmt}: {manifest['totalBytes'] / 1e6:.0f} MB file, {bytes_per_token / 1e6:.0f} MB read per token")
    return deq


def answer_key(fmt, deq):
    model = Qwen3(weights=deq)
    gdir = ROOT / "golden" / fmt
    gdir.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        g = json.loads((ROOT / "golden" / f"{case}.json").read_text())
        cap = {}
        logits = model.forward(g["prompt_ids"], model.new_cache(), capture=cap)
        layers = np.stack([x[-1] for x in cap["layers"]]).astype(np.float32)
        greedy = model.generate(g["prompt_ids"], max_new_tokens=len(g["greedy_ids"]))
        arrays = {}
        for name, arr in [("layers_last", layers), ("last_logits", logits[-1].astype(np.float32))]:
            file = f"{case}.{name}.bin"
            arr.tofile(gdir / file)
            arrays[name] = {"file": f"{fmt}/{file}", "shape": list(arr.shape)}
        top5 = np.argsort(-logits, axis=-1)[:, :5].tolist()
        rec = {"case": case, "prompt_ids": g["prompt_ids"], "greedy_ids": greedy, "top5_ids": top5, "arrays": arrays}
        (gdir / f"{case}.json").write_text(json.dumps(rec))
    print(f"{fmt}: answer key written to golden/{fmt}/")


def main():
    fmts = sys.argv[1:] or list(FORMATS)
    cfg = json.loads((SRC / "config.json").read_text())
    w = load_safetensors(SRC / "model.safetensors")
    for fmt in fmts:
        deq = export(fmt, w, cfg)
        answer_key(fmt, deq)


if __name__ == "__main__":
    main()

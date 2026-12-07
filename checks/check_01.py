#!/usr/bin/env python3
"""Checker for lesson 1 (the weights file). Run it with: ./run 01"""

import json
import struct
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"

from ref import weights  # noqa: E402

results = []


def check(name, fn):
    """Run one check and print ✓, ✗ or · (not written yet)."""
    try:
        fn()
    except NotImplementedError:
        print(f"  ·  {name}: not written yet")
        results.append("todo")
        return False
    except AssertionError as e:
        print(f"  ✗  {name}")
        for line in str(e).splitlines():
            print(f"     {line}")
        results.append("fail")
        return False
    except Exception:
        print(f"  ✗  {name}: your code raised an error")
        lines = traceback.format_exc().rstrip().splitlines()
        for line in lines[-6:]:
            print(f"     {line}")
        results.append("fail")
        return False
    print(f"  ✓  {name}")
    results.append("pass")
    return True


# ---------- helpers the checker uses to know the right answers ----------

def to_bits(values):
    """float32 values -> bf16 bits (keep the top 16 bits)."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def truncated(values):
    """What a float32 becomes after a trip through bf16: its low 16 bits zeroed."""
    return (np.asarray(values, dtype=np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


def expect_float32(arr, what, bits=None):
    assert isinstance(arr, np.ndarray), f"{what} should return a NumPy array, got {type(arr).__name__}"
    if arr.dtype == np.uint32:
        raise AssertionError(
            f"{what} returned uint32. The bits are right after the shift, but they still need to be\n"
            "reinterpreted as float32 with .view(np.float32)."
        )
    assert arr.dtype == np.float32, f"{what} should return float32 values, got {arr.dtype}"
    if bits is not None and arr.size and np.all(arr == 0) and np.any(bits != 0):
        raise AssertionError(
            f"{what} returned all zeros. A uint16 shifted left by 16 overflows to 0:\n"
            "widen to uint32 first (.astype(np.uint32)), then shift."
        )
    as_numbers = [bits.astype(np.float32), (bits.astype(np.uint32) << 16).astype(np.float32)] if bits is not None else []
    if arr.size and any(arr.shape == x.shape and np.array_equal(arr, x) for x in as_numbers):
        raise AssertionError(
            f"{what} gives values like {float(arr.flat[0])!r}: that's the integer converted to a float.\n"
            "Use .view(np.float32) to reinterpret the bits, not .astype(np.float32)."
        )


# ---------- Part A: bf16_to_f32 ----------

def a_known():
    bits = np.array([0x3F80, 0xC040, 0x4000, 0x0000], dtype=np.uint16)
    out = weights.bf16_to_f32(bits)
    expect_float32(out, "bf16_to_f32", bits)
    want = np.array([1.0, -3.0, 2.0, 0.0], dtype=np.float32)
    assert out.shape == want.shape, f"expected shape {want.shape}, got {out.shape}"
    assert np.array_equal(out, want), (
        f"0x3F80, 0xC040, 0x4000, 0x0000 should give {want.tolist()}, got {out.tolist()}"
    )


def a_special():
    bits = np.array([0x8000, 0x7F80, 0xFF80, 0x7FC0], dtype=np.uint16)  # -0, +inf, -inf, nan
    out = weights.bf16_to_f32(bits)
    expect_float32(out, "bf16_to_f32", bits)
    want = np.array([-0.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    ok = np.array_equal(out, want, equal_nan=True) and np.signbit(out[0])
    assert ok, f"0x8000, 0x7F80, 0xFF80, 0x7FC0 should give [-0.0, inf, -inf, nan], got {out.tolist()}"


def a_shape():
    rng = np.random.default_rng(0)
    values = rng.standard_normal((3, 5)).astype(np.float32) * 100
    bits = to_bits(values)
    out = weights.bf16_to_f32(bits)
    expect_float32(out, "bf16_to_f32", bits)
    assert out.shape == (3, 5), f"a (3, 5) input should give a (3, 5) output, got {out.shape}"
    assert np.array_equal(out, truncated(values)), "values are wrong for a (3, 5) array of random numbers"


# ---------- Part B: a tiny file the checker makes ----------

def make_tiny_file(path):
    """Write a small safetensors file. Its data is NOT in the same order as its header."""
    rng = np.random.default_rng(1)
    cube = rng.standard_normal((2, 3, 4)).astype(np.float32)
    half = np.array([0.5, -1.25, 65504.0, 0.001], dtype=np.float16)
    brain = np.array([[1.0, -3.0], [0.5, 3.14159]], dtype=np.float32)
    matrix = (np.arange(6, dtype=np.float32) - 2.5).reshape(2, 3)

    # (name, dtype, raw array as stored, expected float32 result), in the order the bytes are written
    stored = [
        ("zeta.cube", "F32", cube, cube),
        ("alpha.half", "F16", half, half.astype(np.float32)),
        ("mid.brain", "BF16", to_bits(brain), truncated(brain)),
        ("beta.matrix", "F32", matrix, matrix),
    ]
    header, chunks, offset = {}, [], 0
    for name, dtype, raw, _ in stored:
        data = np.ascontiguousarray(raw).tobytes()
        header[name] = {"dtype": dtype, "shape": list(raw.shape), "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    header = {"__metadata__": {"format": "pt"}, **dict(sorted(header.items()))}
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)  # real files pad the header with spaces
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        f.write(b"".join(chunks))
    return {name: want for name, _, _, want in stored}


tiny = {}


def b_load():
    tmp = Path(tempfile.mkdtemp()) / "tiny.safetensors"
    tiny["want"] = make_tiny_file(tmp)
    tiny["got"] = weights.load_safetensors(str(tmp))
    assert isinstance(tiny["got"], dict), f"load_safetensors should return a dict, got {type(tiny['got']).__name__}"


def b_names():
    got, want = tiny["got"], tiny["want"]
    assert "__metadata__" not in got, "the result includes '__metadata__': skip that key, it isn't a tensor"
    assert set(got) == set(want), f"expected tensors {sorted(want)}, got {sorted(got)}"


def b_values():
    got, want = tiny["got"], tiny["want"]
    part_a_ok = results[:3] == ["pass"] * 3
    for name in sorted(want):
        arr = got[name]
        assert isinstance(arr, np.ndarray), f"{name}: expected a NumPy array, got {type(arr).__name__}"
        assert arr.dtype == np.float32, f"{name}: expected float32, got {arr.dtype}"
        assert arr.shape == want[name].shape, f"{name}: expected shape {want[name].shape}, got {arr.shape}"
        if not np.array_equal(arr, want[name]):
            if name == "mid.brain" and not part_a_ok:
                raise AssertionError(f"{name}: the values are wrong. It's a BF16 tensor, so fix bf16_to_f32 first (Part A).")
            raise AssertionError(
                f"{name}: the values are wrong.\n"
                "Remember: data_offsets count from the start of the data section, which begins at byte 8 + N.\n"
                "(In this file the data isn't stored in header order, so reading tensors one after another won't work.)"
            )


# ---------- Part C: the real Qwen3 file ----------

def read_reference(path, names):
    """The checker's own reader, used to check a few real tensors."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        out = {}
        for name in names:
            start, end = header[name]["data_offsets"]
            f.seek(8 + n + start)
            bits = np.frombuffer(f.read(end - start), dtype=np.uint16)
            out[name] = (bits.astype(np.uint32) << 16).view(np.float32).reshape(header[name]["shape"])
        return out


real = {}


def c_load():
    t0 = time.time()
    real["w"] = weights.load_safetensors(str(MODEL_DIR / "model.safetensors"))
    real["seconds"] = time.time() - t0
    assert isinstance(real["w"], dict), f"load_safetensors should return a dict, got {type(real['w']).__name__}"


def c_shapes():
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, hd, L = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["num_hidden_layers"]
    want = {
        "model.embed_tokens.weight": (V, H),
        "lm_head.weight": (V, H),
        "model.norm.weight": (H,),
    }
    for i in range(L):
        p = f"model.layers.{i}."
        want.update({
            p + "input_layernorm.weight": (H,),
            p + "post_attention_layernorm.weight": (H,),
            p + "self_attn.q_proj.weight": (nh * hd, H),
            p + "self_attn.k_proj.weight": (nkv * hd, H),
            p + "self_attn.v_proj.weight": (nkv * hd, H),
            p + "self_attn.o_proj.weight": (H, nh * hd),
            p + "self_attn.q_norm.weight": (hd,),
            p + "self_attn.k_norm.weight": (hd,),
            p + "mlp.gate_proj.weight": (I, H),
            p + "mlp.up_proj.weight": (I, H),
            p + "mlp.down_proj.weight": (H, I),
        })
    got = real["w"]
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    assert not missing, f"{len(missing)} tensors are missing, for example {missing[:3]}"
    assert not extra, f"{len(extra)} unexpected entries, for example {extra[:3]}"
    for name, shape in want.items():
        assert got[name].shape == shape, f"{name}: expected shape {shape}, got {got[name].shape}"
        assert got[name].dtype == np.float32, f"{name}: expected float32, got {got[name].dtype}"


def c_values():
    names = ["model.norm.weight", "model.layers.0.self_attn.q_norm.weight", "model.layers.27.mlp.down_proj.weight"]
    ref = read_reference(MODEL_DIR / "model.safetensors", names)
    for name in names:
        assert np.array_equal(real["w"][name], ref[name]), f"{name}: the values don't match the file"


def main():
    print("Lesson 1: the weights file")

    print("\nPart A: bf16_to_f32")
    check("known values: 0x3F80 → 1.0, 0xC040 → -3.0, 0x4000 → 2.0, 0x0000 → 0.0", a_known)
    check("keeps signs and special values (-0, inf, nan)", a_special)
    check("works on a 2-D array and keeps its shape", a_shape)

    print("\nPart B: a tiny test file (F32, F16 and BF16 tensors)")
    if check("load_safetensors runs", b_load):
        check("returns the right tensor names", b_names)
        check("returns the right shapes and values", b_values)

    print("\nPart C: the real Qwen3-0.6B file")
    if not (MODEL_DIR / "model.safetensors").exists():
        print("  ·  skipped: models/Qwen3-0.6B/model.safetensors isn't downloaded yet (step 0 of the lesson)")
    elif check("loads the whole file", c_load):
        if check("every tensor has the shape config.json says", c_shapes):
            check("values match the file", c_values)
        total = sum(a.size for a in real["w"].values())
        print(f"\n     You just loaded {total:,} numbers in {real['seconds']:.1f} s "
              f"({total * 4 / 1e9:.1f} GB as float32).")

    print()
    if "fail" in results:
        print(f"{results.count('fail')} check(s) failed. Fix those, then run ./run 01 again.")
        sys.exit(1)
    if "todo" in results:
        print("Some functions aren't written yet. Fill in the TODOs in ref/weights.py.")
        sys.exit(1)
    if not real:
        print("Parts A and B pass. Part C runs once the download finishes.")
        return
    print("Lesson 1 done. Answer the three questions at the end of the lesson, then go on to lesson 2.")


if __name__ == "__main__":
    main()

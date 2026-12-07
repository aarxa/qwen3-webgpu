"""Shared helpers for the lesson checkers (lessons 02 onward)."""

import json
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
GOLDEN = ROOT / "golden"
MODEL_DIR = ROOT / "models" / "Qwen3-0.6B"
CASES = ["chat_capital", "chat_haiku", "raw_fox", "chat_long"]

results = []


def check(name, fn):
    try:
        detail = fn()
    except AssertionError as e:
        print(f"  ✗  {name}")
        for line in str(e).splitlines():
            print(f"     {line}")
        results.append("fail")
        return False
    except Exception:
        print(f"  ✗  {name}: raised an error")
        for line in traceback.format_exc().rstrip().splitlines()[-6:]:
            print(f"     {line}")
        results.append("fail")
        return False
    print(f"  ✓  {name}" + (f"  ({detail})" if detail else ""))
    results.append("pass")
    return True


def finish(lesson):
    print()
    if "fail" in results:
        print(f"{results.count('fail')} check(s) failed.")
        sys.exit(1)
    print(f"Lesson {lesson}: all {len(results)} checks pass.")


def need_golden():
    if not (GOLDEN / "raw_fox.json").exists():
        print('No answer key yet. Make it with (needs torch and transformers):\n  python3 tools/make_golden.py')
        sys.exit(1)


@lru_cache(maxsize=None)
def golden(case):
    rec = json.loads((GOLDEN / f"{case}.json").read_text())
    rec["a"] = {name: np.fromfile(GOLDEN / info["file"], dtype=np.float32).reshape(info["shape"])
                for name, info in rec["arrays"].items()}
    return rec


@lru_cache(maxsize=None)
def weights():
    from ref.weights import load_safetensors
    return load_safetensors(MODEL_DIR / "model.safetensors")


@lru_cache(maxsize=None)
def config():
    return json.loads((MODEL_DIR / "config.json").read_text())


def close(got, want, rel=1e-4, what="values"):
    """Max error, measured against the largest value in the answer. Returns a short description."""
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    assert got.shape == want.shape, f"{what}: shape {got.shape}, expected {want.shape}"
    err = float(np.max(np.abs(got - want))) / max(float(np.max(np.abs(want))), 1e-30)
    assert err <= rel, f"{what}: relative error {err:.2e} is above the limit {rel:.0e}"
    return f"relative error {err:.1e}"

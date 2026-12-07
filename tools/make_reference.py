"""Merge benchmark runs into results/reference.json, the recorded numbers the explainer page shows.

    python3 tools/make_reference.py --device "Apple M4 Pro"

Each results/raw/bench-<format>.json is window.__bench from web/bench.html?format=<format>,
saved as JSON. If results/raw/bench-<format>-profile.json exists (from bench.html?format=<format>
&profile, which skips the decode ladder), its prompt timings and profiles replace the ones in the
full run: that's how newer kernels get re-profiled without re-recording the whole ladder.
"""
import argparse
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="Apple M4 Pro")
    args = ap.parse_args()
    formats = {}
    browser = ""
    for f in ("q8", "q4", "bf16"):
        p = ROOT / f"results/raw/bench-{f}.json"
        if not p.exists():
            print(f"missing {p.relative_to(ROOT)}, skipping {f}")
            continue
        run = json.loads(p.read_text())
        browser = run.get("browser") or browser
        formats[f] = {k: run[k] for k in ("bytesPerToken", "ladder", "noCache", "profiles", "prefill", "prefillProfile") if k in run}
        extra = ROOT / f"results/raw/bench-{f}-profile.json"
        if extra.exists():
            later = json.loads(extra.read_text())
            formats[f].update({k: later[k] for k in ("profiles", "prefill", "prefillProfile") if later.get(k)})
            print(f"      profiles and prompt timings from {extra.relative_to(ROOT)}")
        best = run["ladder"][-1]
        print(f"{f:5} {best['tokensPerSecond']:7.1f} tokens/s  {best['gbPerSecond']:5.0f} GB/s  "
              f"({len(run['ladder'])} rungs, {len(formats[f].get('profiles', []))} profiles)")
    out = {"device": args.device, "browser": browser, "date": date.today().isoformat(), "formats": formats}
    (ROOT / "results/reference.json").write_text(json.dumps(out, indent=1))
    print("wrote results/reference.json")


if __name__ == "__main__":
    main()

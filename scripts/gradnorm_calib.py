"""Gradient-norm calibration at the base policy (rule SM1; GPU, one arm per process).

    python scripts/gradnorm_calib.py --mode rloo --splits DRIVE/data/splits.json --steps 10 \
        --out DRIVE/pilot/gradnorm/rloo.json      # modes: rloo, grpo, batch
    python scripts/gradnorm_calib.py --summarize DRIVE/pilot/gradnorm     # -> clip_rule.json

Run each mode in its own process: vLLM does not free GPU memory inside a process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from goodhart.train.calib import MODES, clip_rule, measure, mode_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODES))
    ap.add_argument("--splits")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out")
    ap.add_argument("--local-root", default="/content/goodhart_runs/_calib")
    ap.add_argument("--summarize", help="dir with one <mode>.json per mode")
    a = ap.parse_args()
    if a.summarize:
        d = Path(a.summarize)
        res = clip_rule([json.loads((d / f"{m}.json").read_text()) for m in MODES])
        (d / "clip_rule.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists; skipping {a.mode}")
        return
    cfg = mode_config(a.mode, overrides={"data": {"splits_file": a.splits}})
    res = measure(cfg, Path(a.local_root) / a.mode, a.steps)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    tmp.write_text(json.dumps(res, indent=2))
    tmp.replace(out)
    print(json.dumps({"mode": a.mode, **{k: res[k] for k in ("arm", "median", "min", "max", "weights_unchanged")}}))


if __name__ == "__main__":
    main()

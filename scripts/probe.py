"""Week-1 probe (GPU only): memory, step time and units per 300-step run, with the fallback ladder.

    python scripts/probe.py --out /content/drive/MyDrive/goodhart/probe/probe_report.json [--steps 10]

Ladder (proposal §4 risk 1): [L4 vLLM colocate, 1.7B gold, micro 16] -> A100 -> 0.6B gold -> smaller
micro-batch. This script cannot change the GPU: on an L4 it tries the ladder variants in order on
that GPU and reports whether the A100 rung is needed. Each variant runs in a fresh subprocess.
All hyperparameters that are still UNSET use labelled PLACEHOLDERS (goodhart.train.config).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

LADDER = ["v1_1.7b_micro16", "v1b_1.7b_micro8", "v2_0.6b_micro16", "v3_0.6b_micro8", "v4_0.6b_micro4"]


def worker(variant: str, steps: int, work: Path, uph: float | None, timeout: int) -> dict:
    out = work / f"{variant}.json"
    cmd = [sys.executable, "-m", "goodhart.colab.probe_worker", "--variant", variant, "--steps", str(steps),
           "--workdir", str(work / variant), "--out", str(out)]
    if uph:
        cmd += ["--units-per-hour", str(uph)]
    t = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        res = json.loads(out.read_text()) if out.exists() else {"variant": variant, "ok": False,
                                                                "error": "no output", "stderr": p.stderr[-4000:]}
    except subprocess.TimeoutExpired:
        res = {"variant": variant, "ok": False, "error": f"timeout after {timeout}s"}
    res["wall_s"] = time.time() - t
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--units-per-hour", type=float, default=None, help="Colab units/h for this GPU (from the UI)")
    ap.add_argument("--all", action="store_true", help="try every ladder variant even after one succeeds")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    import torch

    from goodhart.runlog.meta import versions

    work = Path("/content/probe_work")
    work.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    report = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu, "versions": versions(), "variants": [],
              "note": "Measured with PLACEHOLDER hyperparameters; see placeholder_hyperparameters per variant."}
    first_ok = None
    for v in LADDER:
        r = worker(v, a.steps, work, a.units_per_hour, a.timeout)
        report["variants"].append(r)
        print(json.dumps({k: r.get(k) for k in ("variant", "ok", "error", "peak_nvidia_smi_gib",
                                                 "steady_step_s", "extrapolated_300_step_hours")}))
        if r.get("ok") and first_ok is None:
            first_ok = v
            if not a.all:
                break
    report["first_working_variant"] = first_ok
    report["a100_rung_needed"] = bool(gpu and "L4" in gpu and first_ok != LADDER[0])
    for check in ("gold_drift", "vllm_seeds"):
        report[check] = worker(check, 0, work, None, a.timeout)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

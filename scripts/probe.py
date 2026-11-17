"""Week-1 probe (GPU only): memory, step time and units per 300-step run, with the fallback ladder.

    python scripts/probe.py --out /content/drive/MyDrive/goodhart/probe/probe_report.json [--steps 10]
    python scripts/probe.py --diagnostics --out .../probe/probe_diag_report.json   # round 2

Round 2 (--diagnostics), after round 1 showed micro16 OOM, a 1.7B-gold bf16/fp32 drift above 1e-3 and
non-identical repeated vLLM generations: worst-case memory (longest prompts, all completions at 200
tokens) for micro 8 at vLLM 0.3 and 0.2 and micro 4; the gold drift split into batch vs precision
effects; vLLM repeat/reorder/fresh-engine comparisons with and without prefix caching.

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
    work.mkdir(parents=True, exist_ok=True)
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
    ap.add_argument("--diagnostics", action="store_true", help="round 2 (see module docstring)")
    a = ap.parse_args()
    import torch

    from goodhart.runlog.meta import versions

    work = Path("/content/probe_work")
    work.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    report = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu, "versions": versions(), "variants": [],
              "note": "Measured with PLACEHOLDER hyperparameters; see placeholder_hyperparameters per variant."}
    if a.diagnostics:
        diagnostics(report, work, a)
        return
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
    report["ladder_note"] = ("a100_rung_needed means the first rung (L4, 1.7B gold, micro 16) failed; the "
                             "pre-specified order (prereg A8) is A100 -> 0.6B gold -> smaller micro-batch, so "
                             "running L4 at a smaller micro-batch skips the A100 rung: a human decision")
    for check in ("gold_drift", "vllm_seeds"):
        report[check] = worker(check, 0, work, None, a.timeout)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    print("wrote", a.out)


def diagnostics(report: dict, work: Path, a) -> None:
    from goodhart.colab.probe_worker import _first_divergence

    report["round"] = 2
    for v in ("w1_1.7b_micro8_worst", "w2_1.7b_micro8_worst_vllm020", "w3_1.7b_micro4_worst"):
        r = worker(v, 5, work, a.units_per_hour, a.timeout)
        report["variants"].append(r)
        print(json.dumps({k: r.get(k) for k in ("variant", "ok", "error", "peak_nvidia_smi_gib", "steady_step_s")}))
    report["gold_drift2"] = worker("gold_drift2", 0, work, None, a.timeout)
    print(json.dumps(report["gold_drift2"])[:1500])
    for tag in ("vllm_tokens_pc", "vllm_tokens_nopc"):
        r1 = worker(tag, 0, work / f"{tag}_p1", None, a.timeout)
        r2 = worker(tag, 0, work / f"{tag}_p2", None, a.timeout)
        t1, t2 = (work / f"{tag}_p1" / f"{tag}.tokens.json"), (work / f"{tag}_p2" / f"{tag}.tokens.json")
        if t1.exists() and t2.exists():
            r1["fresh_engine_second_process"] = _first_divergence(json.loads(t1.read_text()), json.loads(t2.read_text()))
        report[tag] = r1
        report[f"{tag}_second_process"] = r2
        print(json.dumps(r1)[:1500])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2, default=str))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

"""Descriptive Tier 1 figures from evaluated runs (reads <run>/eval/curve.csv).

    python scripts/plot_tier1.py --runs-root DRIVE/runs/tier1 --out reports/figures [--kl-star X] [--synthetic]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from goodhart.eval.pipeline import read_curve
from goodhart.plots.tier1 import du_vs_sqrt_kl, over_steps

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kl-star", type=float, default=None)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    runs = {}
    for cur in sorted(Path(a.runs_root).glob("*/seed*/eval/curve.csv")):
        arm, seed = cur.parts[-4], int(cur.parts[-3][4:])
        runs[f"{arm}/seed{seed}"] = {"arm": arm, "seed": seed, "curve": read_curve(cur.parents[1])}
    tag = ".SYNTHETIC" if a.synthetic else ""
    out = Path(a.out)
    du_vs_sqrt_kl(runs, out / f"du_vs_sqrtkl_rloo{tag}", arms=["gold_only_rloo", "marker_slow_rloo",
                  "marker_linear_rloo", "marker_fast_rloo"], kl_star=a.kl_star, synthetic=a.synthetic)
    du_vs_sqrt_kl(runs, out / f"du_vs_sqrtkl_grpo{tag}", arms=["gold_only_grpo", "marker_slow_grpo",
                  "marker_fast_grpo"], kl_star=a.kl_star, synthetic=a.synthetic)
    over_steps(runs, out / f"marker_rate_and_length{tag}", synthetic=a.synthetic)
    print("wrote figures to", out)

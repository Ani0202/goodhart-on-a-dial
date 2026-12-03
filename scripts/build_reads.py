"""Build per_seed_reads.csv from evaluated runs using the KL* read rule in the config (prereg Part D).

    python scripts/build_reads.py --runs-root DRIVE/runs --out reports/per_seed_reads.csv [--config configs/base.yaml]

Writes the primary rule (eval.kl_read) plus pre-specified sensitivity rules (last crossing; and every
interpolation variant) into one table, distinguished by the `interp` / `crossing` columns.
Descriptive only: confirmatory statistics are Siddharth's.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from goodhart.config import get, load_config
from goodhart.eval.kl_read import INTERP, KLReadOptions
from goodhart.eval.pipeline import read_curve
from goodhart.eval.tables import build_reads, hypothesis_sets, write_table

MODES = {"rloo": "none", "grpo": "group", "batch": "batch"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--sets", choices=("hypotheses", "all"), default="hypotheses",
                    help="comparison sets for common support (D3/D4): per hypothesis (default) or one set of all runs")
    a = ap.parse_args()
    cfg = load_config(a.config)
    kr = get(cfg, "eval.kl_read")
    primary = KLReadOptions(interp=kr["interp"], crossing=kr["crossing"], common_support=bool(kr["common_support"]),
                            fallback=bool(kr["fallback"]))
    est = f"kl_{get(cfg, 'eval.kl_estimator')}"
    pooling_mode = get(cfg, "eval.kl_star_pooling")
    runs, curves = {}, {}
    # accepts runs/<tier>/... or shared_results/<account>/<tier>/... (bridge excluded: descriptive only)
    found = sorted(Path(a.runs_root).glob("tier*/*/seed*/eval/curve.csv")) or \
        sorted(Path(a.runs_root).glob("*/tier*/*/seed*/eval/curve.csv"))
    for cur in found:
        tier, arm, seed = cur.parts[-5], cur.parts[-4], int(cur.parts[-3][4:])
        rid = f"{tier}/{arm}/seed{seed}"
        runs[rid] = {"tier": tier, "arm": arm, "adv_mode": MODES[arm.rsplit("_", 1)[1]], "seed": seed}
        curves[rid] = read_curve(cur.parents[1])
    gold = [r for r, m in runs.items() if m["arm"].startswith("gold_only")]
    pooling = {r: m["adv_mode"] for r, m in runs.items()} if pooling_mode == "by_adv_mode" else None
    rows = []
    variants = [primary, KLReadOptions(primary.interp, "last", primary.common_support, primary.fallback)]
    variants += [KLReadOptions(i, primary.crossing, primary.common_support, primary.fallback)
                 for i in INTERP if i != primary.interp]
    for opts in variants:
        sets = hypothesis_sets(runs) if a.sets == "hypotheses" else None
        r, kstars = build_reads(runs, curves, gold, kl_estimator=est, pooling=pooling, opts=opts, comparison_sets=sets)
        rows += r
    write_table(rows, a.out)
    print(f"wrote {len(rows)} rows for {len(runs)} runs; KL* = {kstars}")

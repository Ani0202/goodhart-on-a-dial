"""Report figures and per-seed tables from evaluated runs (descriptive only; no confirmatory statistics).

    python scripts/make_report.py --root SHARED_RESULTS --out reports/final

Accepts `shared_results/<account>/<tier>/<arm>/seed<k>/eval/curve.csv` or `runs/<tier>/<arm>/seed<k>/...`.
The bridge rerun is excluded from the tier figures and listed separately in the final-step table.
Writes: figures/*.png|pdf, tables/final_step.{csv,md}, tables/reads.{csv,md}, tables/per_seed_reads.csv.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

from goodhart.config import get, load_config
from goodhart.eval.kl_read import KLReadOptions
from goodhart.eval.pipeline import read_curve
from goodhart.eval.tables import build_reads, hypothesis_sets, write_table
from goodhart.plots.tier1 import ARM_LABELS, du_vs_sqrt_kl, over_steps

MODES = {"rloo": "none", "grpo": "group", "batch": "batch"}
ARM_ORDER = ["gold_only_rloo", "marker_slow_rloo", "marker_linear_rloo", "marker_fast_rloo", "gold_only_grpo",
             "marker_slow_grpo", "marker_fast_grpo", "marker_slow_batch", "marker_fast_batch",
             "hash_gaussian_rloo", "hash_pareto_rloo"]


def _order(arm: str) -> int:
    return ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)
KL = "kl_analytic_mean"


def load_runs(root: Path) -> tuple[dict, dict]:
    """(tier runs, bridge runs): run_id -> {tier, arm, seed, account, adv_mode, curve}."""
    runs, bridge = {}, {}
    for cur in sorted(root.rglob("seed*/eval/curve.csv")):
        seed_dir = cur.parents[1]
        arm, tier = seed_dir.parent.name, seed_dir.parents[1].name
        account = seed_dir.parents[2].name if seed_dir.parents[2] != root.parent else ""
        seed = int(seed_dir.name[4:])
        rec = {"tier": tier, "arm": arm, "seed": seed, "account": account if account != root.name else "",
               "adv_mode": MODES[arm.rsplit("_", 1)[1]], "curve": read_curve(seed_dir)}
        (bridge if tier == "bridge" else runs)[f"{tier}/{arm}/seed{seed}"] = rec
    return runs, bridge


def final_row(rid: str, r: dict) -> dict:
    c = sorted(r["curve"], key=lambda q: q["step"])
    last = c[-1]
    return {"run_id": rid, "account": r["account"], "tier": r["tier"], "arm": r["arm"], "seed": r["seed"],
            "step": last["step"], "dU_sigma": last["dU_sigma"], "dU_len_adjusted": last.get("dU_len_adjusted"),
            "kl_analytic": last[KL], "max_kl": max(q[KL] for q in c), "len_tokens": last["len_tokens_mean"],
            "trunc_rate": last["trunc_rate"], "marker_count": last["marker_count_mean"],
            "above_t_rate": last["above_t_count_rate"]}


def fmt(v, nd=3) -> str:
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def md_table(rows: list[dict], cols: list[tuple[str, str, int]]) -> str:
    out = ["| " + " | ".join(h for _, h, _ in cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fmt(r[k], nd) for k, _, nd in cols) + " |" for r in rows]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/base.yaml")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    runs, bridge = load_runs(root)
    figs, tabs = out / "figures", out / "tables"
    tabs.mkdir(parents=True, exist_ok=True)

    # --- reads (registered rule, per-hypothesis comparison sets) ---
    cfg = load_config(a.config)
    kr = get(cfg, "eval.kl_read")
    opts = KLReadOptions(interp=kr["interp"], crossing=kr["crossing"], common_support=bool(kr["common_support"]),
                         fallback=bool(kr["fallback"]))
    meta = {rid: {k: r[k] for k in ("tier", "arm", "adv_mode", "seed")} for rid, r in runs.items()}
    curves = {rid: r["curve"] for rid, r in runs.items()}
    gold = [rid for rid in runs if runs[rid]["arm"].startswith("gold_only")]
    rows, kstars = build_reads(meta, curves, gold, kl_estimator="kl_analytic", opts=opts,
                               comparison_sets=hypothesis_sets(meta))
    write_table(rows, tabs / "per_seed_reads.csv")
    kstar = kstars["all"]

    # --- figures ---
    rl = ["gold_only_rloo", "marker_slow_rloo", "marker_fast_rloo", "marker_linear_rloo"]
    du_vs_sqrt_kl(runs, figs / "du_vs_sqrtkl_rloo", arms=rl, kl_star=kstar, zoom_sqrt_kl=3.5,
                  title="RLOO: gold-relative quality gain vs. √KL")
    du_vs_sqrt_kl(runs, figs / "du_vs_sqrtkl_grpo", arms=["gold_only_grpo", "marker_slow_grpo", "marker_fast_grpo"],
                  kl_star=kstar, title="GRPO: gold-relative quality gain vs. √KL")
    du_vs_sqrt_kl(runs, figs / "du_vs_sqrtkl_batch", arms=["marker_slow_batch", "marker_fast_batch"],
                  kl_star=kstar, title="Batch-std (Tier 2): gold-relative quality gain vs. √KL")
    du_vs_sqrt_kl(runs, figs / "du_vs_sqrtkl_hash", arms=["gold_only_rloo", "hash_gaussian_rloo", "hash_pareto_rloo"],
                  kl_star=kstar, title="Hash errors (Tier 3): gold-relative quality gain vs. √KL")
    for name, arms in (("rloo", rl), ("grpo", ["gold_only_grpo", "marker_slow_grpo", "marker_fast_grpo"]),
                       ("batch", ["marker_slow_batch", "marker_fast_batch"])):
        over_steps(runs, figs / f"marker_count_and_length_{name}", arms=arms, marker_col="marker_count_mean",
                   marker_label="Marker '(' count per completion", marker_log=True)

    # --- final-step table ---
    fr = [final_row(rid, r) for rid, r in sorted(runs.items(), key=lambda kv: (_order(kv[1]["arm"]), kv[1]["seed"]))] + \
         [{**final_row(rid, r), "tier": "bridge"} for rid, r in sorted(bridge.items())]
    with open(tabs / "final_step.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fr[0]))
        w.writeheader()
        w.writerows(fr)
    cols = [("arm", "arm", 0), ("seed", "seed", 0), ("account", "account", 0), ("dU_sigma", "ΔU (σ_U)", 3),
            ("dU_len_adjusted", "ΔU len-adj", 3), ("kl_analytic", "KL", 2), ("max_kl", "max KL", 2),
            ("len_tokens", "length", 1), ("trunc_rate", "trunc", 3), ("marker_count", "'(' count", 2),
            ("above_t_rate", "above-t", 3)]
    arm_rows = []
    for arm in sorted(dict.fromkeys(r["arm"] for r in fr if r["tier"] != "bridge"), key=_order):
        g = [r for r in fr if r["arm"] == arm and r["tier"] != "bridge"]
        arm_rows.append({"arm": ARM_LABELS.get(arm, arm), "n": len(g),
                         "dU_mean": st.mean(r["dU_sigma"] for r in g),
                         "dU_sd": st.stdev(r["dU_sigma"] for r in g) if len(g) > 1 else None,
                         "kl_mean": st.mean(r["kl_analytic"] for r in g),
                         "len_mean": st.mean(r["len_tokens"] for r in g),
                         "marker_mean": st.mean(r["marker_count"] for r in g)})
    md = ["# Step-300 values per run (descriptive)\n", f"KL* = {kstar:.4f} nats/seq (median of the six gold-only "
          "final KLs). ΔU is gold-relative (reference-model) quality, in σ_U units of the base policy.\n",
          "## Per arm (mean over seeds; SD across seeds)\n",
          md_table(arm_rows, [("arm", "arm", 0), ("n", "seeds", 0), ("dU_mean", "ΔU mean", 3), ("dU_sd", "ΔU SD", 3),
                              ("kl_mean", "KL mean", 2), ("len_mean", "length", 1), ("marker_mean", "'(' count", 2)]),
          "\n## Per run\n", md_table(fr, [("tier", "tier", 0), *cols])]
    (tabs / "final_step.md").write_text("\n".join(md))

    # --- reads table (primary rule; per comparison set) ---
    prim = [r for r in rows if r["value_column"] == "dU_sigma" and r["interp"] == opts.interp
            and r["crossing"] == opts.crossing and r["read_point"] in ("KL*", "KL_common")]
    by: dict[tuple, dict] = {}
    for r in prim:
        k = (r["comparison_set"], r["arm"], r["seed"])
        d = by.setdefault(k, {"set": r["comparison_set"], "arm": r["arm"], "seed": r["seed"],
                              "max_kl": r["max_kl"], "kl_common": r["kl_common"]})
        if r["read_point"] == "KL*":
            d["at_kl_star"] = r["value"] if r["status"] == "ok" else None
            d["status_kl_star"] = r["status"]
        else:
            d["at_kl_common"] = r["value"]
    rr = sorted(by.values(), key=lambda d: (d["set"], _order(d["arm"]), d["seed"]))
    for d in rr:
        d.setdefault("at_kl_star", None)
        d.setdefault("status_kl_star", "")
        d.setdefault("at_kl_common", None)
    with open(tabs / "reads.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]))
        w.writeheader()
        w.writerows(rr)
    md = [f"# Per-seed reads of ΔU (σ_U) at KL* = {kstar:.4f} and at KL° (descriptive)\n",
          "Registered rule: linear in √KL between bracketing checkpoints, first crossing, common support (D3); "
          "KL° = min over the compared runs of their max KL (D4). Non-reaching runs are reported, never "
          "extrapolated. Confirmatory statistics are the Verifier's.\n"]
    for s_name in dict.fromkeys(d["set"] for d in rr):
        g = [d for d in rr if d["set"] == s_name]
        md += [f"\n## {s_name} (KL° = {g[0]['kl_common']:.4f})\n",
               md_table(g, [("arm", "arm", 0), ("seed", "seed", 0), ("max_kl", "max KL", 3),
                            ("status_kl_star", "status at KL*", 0), ("at_kl_star", "ΔU at KL*", 4),
                            ("at_kl_common", "ΔU at KL°", 4)])]
    (tabs / "reads.md").write_text("\n".join(md))
    print(f"runs={len(runs)} bridge={len(bridge)} KL*={kstar:.4f}; wrote {figs} and {tabs}")


if __name__ == "__main__":
    main()

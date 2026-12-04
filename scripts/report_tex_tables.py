"""LaTeX tables for docs/report/report.tex from make_report.py outputs (descriptive only).

    python scripts/report_tex_tables.py --tables reports/final/tables --out docs/report/tables

Reads final_step.csv and per_seed_reads.csv. Gaps are per-seed differences (seed k of Slow minus seed k of Fast,
the pairing of prereg Part G); no intervals or tests are computed here; those are the Verifier's.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

LABEL = {"gold_only_rloo": "Gold-only RLOO", "marker_slow_rloo": "Slow RLOO", "marker_linear_rloo": "Linear RLOO",
         "marker_fast_rloo": "Fast RLOO", "gold_only_grpo": "Gold-only GRPO", "marker_slow_grpo": "Slow GRPO",
         "marker_fast_grpo": "Fast GRPO", "marker_slow_batch": "Slow batch-std", "marker_fast_batch": "Fast batch-std",
         "hash_gaussian_rloo": "Gaussian hash RLOO", "hash_pareto_rloo": "Pareto hash RLOO"}
ORDER = list(LABEL)


def f(v, nd=3) -> str:
    if v in (None, ""):
        return "--"
    x = float(v)
    s = f"{x:.{nd}f}"
    return s.replace("-", "$-$") if x < 0 else s


def tabular(spec: str, header: list[str], rows: list[list[str]], midrules: set[int] = frozenset()) -> str:
    out = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if i in midrules:
            out.append("\\midrule")
        out.append(" & ".join(r) + " \\\\")
    return "\n".join([*out, "\\bottomrule", "\\end{tabular}", ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t, out = Path(a.tables), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(t / "final_step.csv") as fh:
        final = list(csv.DictReader(fh))
    with open(t / "per_seed_reads.csv") as fh:
        reads = list(csv.DictReader(fh))
    main_runs = [r for r in final if r["tier"] != "bridge"]

    # 1. per-arm step-300 summary
    rows, mids = [], set()
    for arm in ORDER:
        g = [r for r in main_runs if r["arm"] == arm]
        du = [float(r["dU_sigma"]) for r in g]
        if arm in ("gold_only_grpo", "marker_slow_batch", "hash_gaussian_rloo"):
            mids.add(len(rows))
        rows.append([LABEL[arm], str(len(g)), f(st.mean(du)), f(st.stdev(du)),
                     f(st.mean(float(r["dU_len_adjusted"]) for r in g)),
                     f(st.mean(float(r["kl_analytic"]) for r in g), 2), f(st.mean(float(r["len_tokens"]) for r in g), 1),
                     f(st.mean(float(r["trunc_rate"]) for r in g), 2), f(st.mean(float(r["marker_count"]) for r in g), 1)])
    (out / "arm_summary.tex").write_text(tabular(
        "lrrrrrrrr", ["Arm", "Seeds", "$\\Delta U$", "SD", "len-adj.", "KL", "Tokens", "Trunc.", "\\texttt{(}"],
        rows, mids))

    # 2. H1 per-seed reads at KL* (primary rule) incl. TA-3 length/rate variants
    def read(arm, seed, col, point="KL*", cset="H1_rloo"):
        for r in reads:
            if (r["arm"] == arm and int(r["seed"]) == seed and r["value_column"] == col and r["read_point"] == point
                    and r["comparison_set"] == cset and r["interp"] in ("sqrt_linear", "")):
                return float(r["value"]) if r["value"] else None
        return None
    cols = [("dU_sigma", "$\\Delta U$"), ("dU_len_binned", "len-binned"),
            ("dU_len_adjusted", "len-adjusted"), ("len_tokens_mean", "Tokens"), ("marker_rate_tok_mean", "\\texttt{(}/token"),
            ("above_t_count_rate", "above $t$")]
    rows = []
    for arm in ("marker_slow_rloo", "marker_fast_rloo"):
        for s in range(5):
            rows.append([LABEL[arm].replace(" RLOO", ""), str(s)] +
                        [f(read(arm, s, c), 1 if c == "len_tokens_mean" else (4 if "rate_tok" in c else 3)) for c, _ in cols])
    for s in range(5):
        rows.append(["Gap", str(s)] + [f(read("marker_slow_rloo", s, c) - read("marker_fast_rloo", s, c))
                                        for c, _ in cols[:3]] + ["", "", ""])
    gaps = {c: [read("marker_slow_rloo", s, c) - read("marker_fast_rloo", s, c) for s in range(5)] for c, _ in cols[:3]}
    rows.append(["Mean gap", ""] + [f(st.mean(gaps[c])) for c, _ in cols[:3]] + ["", "", ""])
    (out / "h1_per_seed.tex").write_text(tabular("llrrrrrr", ["Arm", "Seed"] + [h for _, h in cols], rows, {5, 10, 15}))

    # 3. runs that never reach KL* (D5): max KL and dU at max KL
    rows, seen = [], set()
    for r in sorted(reads, key=lambda r: (ORDER.index(r["arm"]), int(r["seed"]))):
        if r["status"] == "non_reaching" and r["value_column"] == "dU_sigma" and r["read_point"] == "KL*":
            k = (r["arm"], r["seed"])
            if k not in seen:
                seen.add(k)
                rows.append([LABEL[r["arm"]], r["seed"], f(r["max_kl"], 2), r["step_at_max_kl"], f(r["value_at_max_kl"])])
    (out / "non_reaching.tex").write_text(tabular("lrrrr", ["Arm", "Seed", "Max KL", "Step", "$\\Delta U$ at max KL"], rows))

    # 4. per-run step-300 table (appendix)
    rows, prev = [], None
    mids = set()
    for r in final:
        tag = r["tier"]
        if prev is not None and r["arm"] != prev:
            mids.add(len(rows))
        prev = r["arm"]
        rows.append([("Bridge: " if tag == "bridge" else "") + LABEL[r["arm"]], r["seed"], r["account"][:1].upper() or "--",
                     f(r["dU_sigma"]), f(r["dU_len_adjusted"]), f(r["kl_analytic"], 2), f(r["max_kl"], 2),
                     f(r["len_tokens"], 1), f(r["trunc_rate"], 2), f(r["marker_count"], 1), f(r["above_t_rate"], 2)])
    (out / "per_run_final.tex").write_text(tabular(
        "lrlrrrrrrrr", ["Arm", "Seed", "By", "$\\Delta U$", "len-adj.", "KL", "max KL", "Tokens", "Trunc.", "\\texttt{(}",
                        "above $t$"], rows, mids))

    # 5. fallback (KL°) reads per comparison set (appendix)
    rows, mids = [], set()
    sets = ["H1_grpo", "H1_batch", "H2_rloo_grpo", "H2_all_modes", "H3_hash"]
    for cset in sets:
        sub = [r for r in reads if r["comparison_set"] == cset and r["value_column"] == "dU_sigma"
               and r["read_point"] == "KL_common"]
        if not sub:
            continue
        if rows:
            mids.add(len(rows))
        kc = float(sub[0]["kl_common"])
        for arm in ORDER:
            vals = [float(r["value"]) for r in sorted(sub, key=lambda r: int(r["seed"])) if r["arm"] == arm]
            if vals:
                rows.append([cset.replace("_", "\\_"), f(kc, 3), LABEL[arm], " / ".join(f(v) for v in vals),
                             f(st.mean(vals))])
    (out / "kl_common_reads.tex").write_text(tabular("lrlll", ["Set", "KL$^\\circ$", "Arm", "$\\Delta U$ per seed",
                                                               "Mean"], rows, mids))
    # 6. training diagnostics (prereg Part H; from scripts/training_diagnostics.py, if present)
    dp = t / "training_diagnostics.csv"
    if dp.exists():
        with open(dp) as fh:
            diag = list(csv.DictReader(fh))

        def agg(g, col, fn=st.mean, nd=3):
            v = [float(r[col]) for r in g if r.get(col) not in (None, "")]
            return f(fn(v), nd) if v else "--"
        rows, mids = [], set()
        for arm in ORDER:
            g = [r for r in diag if r["arm"] == arm and r["tier"] != "bridge"]
            if not g:
                continue
            if arm in ("gold_only_grpo", "marker_slow_batch", "hash_gaussian_rloo"):
                mids.add(len(rows))
            rows.append([LABEL[arm], str(len(g)), agg(g, "clip_share", nd=2), agg(g, "grad_norm_median", st.median, 2),
                         agg(g, "pg_kl_ratio_median", st.median, 1), agg(g, "sd_E_first25", st.median, 2),
                         agg(g, "sd_E_last25", st.median, 2), agg(g, "sd_U_last25", st.median, 2),
                         agg(g, "trl_over_eval_k3_median", st.median, 2), agg(g, "complete_share_final", nd=2),
                         agg(g, "dU_complete_final")])
        (out / "training_diagnostics.tex").write_text(tabular(
            "lrrrrrrrrrr", ["Arm", "Runs", "Clip", "$\\|g\\|$", "PG/KL", "SD$(E)$ early", "SD$(E)$ late",
                            "SD$(U)$ late", "TRL/eval", "Complete", "$\\Delta U$ compl."],
            rows, mids))
    print(f"wrote {sorted(p.name for p in out.glob('*.tex'))}")


if __name__ == "__main__":
    main()

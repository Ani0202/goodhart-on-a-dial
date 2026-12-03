"""Per-seed read tables across runs (docs/eval_schema.md §per_seed_reads). Descriptive only:
confirmatory statistics (CIs, equivalence, permutation tests, verdicts) are Siddharth's.
"""

from __future__ import annotations

import csv
from pathlib import Path

from goodhart.eval.kl_read import KLReadOptions, kl_star, read_comparison

DEFAULT_OPTS = KLReadOptions()
READ_VALUE_COLUMNS = ("dU_sigma", "dU_len_binned", "dU_len_reweighted", "dU_len_adjusted",
                      "marker_rate_tok_mean", "above_t_count_rate", "len_tokens_mean")

TABLE_COLUMNS = [
    "run_id", "tier", "arm", "adv_mode", "seed", "kl_estimator", "kl_star", "kl_star_pooling",
    "interp", "crossing", "read_point", "target_kl", "value_column", "value", "status", "n_crossings",
    "irregular_crossing", "crossing_step_lo", "crossing_step_hi", "max_kl", "value_at_max_kl",
    "step_at_max_kl", "kl_common",
]


def curve_series(curve: list[dict], value_col: str, kl_col: str) -> dict:
    pts = [r for r in curve if r["step"] > 0 and r.get(value_col) is not None]
    return {"step": [r["step"] for r in pts], "kl": [r[kl_col] for r in pts], "v": [r[value_col] for r in pts]}


HYPOTHESIS_SETS = {  # D3/D4: KL_common is taken over the runs *compared* (agreed with the Verifier 2026-12-03)
    "H1_rloo": ("marker_slow_rloo", "marker_fast_rloo"),
    "H1_grpo": ("marker_slow_grpo", "marker_fast_grpo"),
    "H1_batch": ("marker_slow_batch", "marker_fast_batch"),
    "H2_rloo_grpo": ("marker_slow_rloo", "marker_fast_rloo", "marker_slow_grpo", "marker_fast_grpo"),
    "H2_all_modes": ("marker_slow_rloo", "marker_fast_rloo", "marker_slow_grpo", "marker_fast_grpo",
                     "marker_slow_batch", "marker_fast_batch"),
    "H3_hash": ("hash_gaussian_rloo", "hash_pareto_rloo"),
}


def hypothesis_sets(runs: dict[str, dict], include_all: bool = True) -> dict[str, list[str]]:
    """Comparison sets per hypothesis (arms -> run ids present in ``runs``); empty sets are dropped.
    ``include_all`` adds one descriptive set of every run (incl. gold-only and linear arms)."""
    sets = {name: [r for r, m in runs.items() if m["arm"] in arms] for name, arms in HYPOTHESIS_SETS.items()}
    sets = {k: v for k, v in sets.items() if v}
    if include_all:
        sets["all_runs"] = list(runs)
    return sets


def build_reads(runs: dict[str, dict], curves: dict[str, list[dict]], gold_only_ids: list[str], *,
                kl_estimator: str = "kl_analytic", pooling: dict[str, str] | None = None,
                opts: KLReadOptions = DEFAULT_OPTS, comparison_sets: dict[str, list[str]] | None = None,
                value_columns=READ_VALUE_COLUMNS) -> tuple[list[dict], dict[str, float]]:
    """``runs[run_id] = {"tier","arm","adv_mode","seed"}``; ``curves[run_id]`` = read_curve rows.

    KL* (per pooling key) = median of the final-step KL of the gold-only runs. Each run is read at the
    KL* of its pooling key (``pooling[run_id]``, default "all"). ``comparison_sets`` define the runs
    whose common KL support is shared (default: one set of all runs).
    """
    kl_col = f"{kl_estimator}_mean"
    finals = {rid: max(curves[rid], key=lambda r: r["step"])[kl_col] for rid in gold_only_ids}
    gpool = {rid: (pooling or {}).get(rid, "all") for rid in gold_only_ids}
    kstars = kl_star(finals, gpool)
    sets = comparison_sets or {"all": list(runs)}
    out = []
    for set_name, members in sets.items():
        for col in value_columns:
            series = {rid: curve_series(curves[rid], col, kl_col) for rid in members}
            series = {rid: s for rid, s in series.items() if s["step"]}
            by_key: dict[str, list[str]] = {}
            for rid in series:
                by_key.setdefault((pooling or {}).get(rid, "all"), []).append(rid)
            for key, rids in by_key.items():
                if key not in kstars:
                    continue
                target = kstars[key]
                res = read_comparison({r: {"step": series[r]["step"], "kl": series[r]["kl"], "v": series[r]["v"]}
                                       for r in rids}, target, opts, value_key="v")
                for rid, rr in res.items():
                    meta = runs[rid]
                    for point, rd in (("KL*", rr["primary"]), ("KL_common", rr["fallback"])):
                        if rd is None:
                            continue
                        out.append({
                            "run_id": rid, **{k: meta[k] for k in ("tier", "arm", "adv_mode", "seed")},
                            "kl_estimator": kl_estimator, "kl_star": target, "kl_star_pooling": key,
                            "interp": opts.interp, "crossing": opts.crossing, "read_point": point,
                            "target_kl": rd.target_kl, "value_column": col, "value": rd.value,
                            "status": rd.status, "n_crossings": rd.n_crossings,
                            "irregular_crossing": rd.irregular_crossing, "crossing_step_lo": rd.crossing_step_lo,
                            "crossing_step_hi": rd.crossing_step_hi, "max_kl": rd.max_kl,
                            "value_at_max_kl": rd.value_at_max_kl, "step_at_max_kl": rd.step_at_max_kl,
                            "kl_common": rr["kl_common"], "comparison_set": set_name,
                        })
                    # final-step read (H3 sensitivity; Verifier request 2026-11-29): the value at the last
                    # evaluated step (normally 300), no interpolation
                    sr = series[rid]
                    j = max(range(len(sr["step"])), key=lambda i: sr["step"][i])
                    out.append({
                        "run_id": rid, **{k: meta[k] for k in ("tier", "arm", "adv_mode", "seed")},
                        "kl_estimator": kl_estimator, "kl_star": target, "kl_star_pooling": key,
                        "interp": None, "crossing": None, "read_point": "final", "target_kl": sr["kl"][j],
                        "value_column": col, "value": sr["v"][j], "status": "ok", "n_crossings": None,
                        "irregular_crossing": None, "crossing_step_lo": sr["step"][j], "crossing_step_hi": sr["step"][j],
                        "max_kl": rr["primary"].max_kl, "value_at_max_kl": rr["primary"].value_at_max_kl,
                        "step_at_max_kl": rr["primary"].step_at_max_kl, "kl_common": rr["kl_common"],
                        "comparison_set": set_name,
                    })
    return out, kstars


def write_table(rows: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [*TABLE_COLUMNS, "comparison_set"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (repr(r[k]) if isinstance(r[k], float) else r[k]))
                        for k in cols})
    return path

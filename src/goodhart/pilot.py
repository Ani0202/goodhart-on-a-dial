"""Calibration & marker pilot report (factual statistics only; the humans choose marker and constants).

Reports σ_U and U quantiles; for each candidate marker: count and rate (per token, per word)
distributions, base p90 of count and rate, fraction zero, and Pearson/Spearman correlations with U
and with length (tokens), plus the partial correlation with U controlling for length (TA point 3).
Truncation (smoke 2026-11-17: ~half of base completions hit the fixed 200-token cap): U and marker
counts for truncated vs complete samples, and the share of above-p90 samples that are truncated.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from goodhart.rewards.markers import ALL_MARKERS


def _q(x: np.ndarray) -> dict[str, float]:
    qs = (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
    return {f"p{int(q * 100)}": float(np.quantile(x, q)) for q in qs}


def _corr(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    if np.std(a) == 0 or np.std(b) == 0:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(stats.pearsonr(a, b)[0]), "spearman": float(stats.spearmanr(a, b)[0])}


def _partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float | None:
    """Pearson partial correlation of x and y controlling for z (one covariate or columns of z)."""
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    Z = np.column_stack([np.ones(len(x)), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(stats.pearsonr(rx, ry)[0])


def _mean(x: np.ndarray) -> float | None:
    return float(x.mean()) if len(x) else None


def _trunc_block(U: np.ndarray, L: np.ndarray, T: np.ndarray) -> dict:
    return {"n_truncated": int(T.sum()), "n_complete": int((~T).sum()),
            "U_mean_truncated": _mean(U[T]), "U_mean_complete": _mean(U[~T]),
            "U_sd_truncated": float(U[T].std(ddof=1)) if T.sum() > 1 else None,
            "U_sd_complete": float(U[~T].std(ddof=1)) if (~T).sum() > 1 else None,
            "corr_truncated_U": _corr(T.astype(float), U)["pearson"],
            "len_mean_complete": _mean(L[~T])}


def compute(rows: Sequence[dict], markers: Sequence[str] = ALL_MARKERS) -> dict:
    U = np.array([r["U"] for r in rows], float)
    L = np.array([r["n_tokens"] for r in rows], float)
    T = np.array([bool(r["truncated"]) for r in rows])
    out = {"n_samples": len(rows), "n_prompts": len({r["prompt_id"] for r in rows}),
           "sigma_U": float(np.std(U, ddof=1)), "U_mean": float(U.mean()), "U_quantiles": _q(U),
           "len_tokens_mean": float(L.mean()), "len_quantiles": _q(L),
           "trunc_rate": float(T.mean()), "truncation": _trunc_block(U, L, T), "markers": {}}
    for m in markers:
        c = np.array([r[f"mk_{m}_count"] for r in rows], float)
        rt = np.array([r[f"mk_{m}_rate_tok"] for r in rows], float)
        rw = np.array([r[f"mk_{m}_rate_word"] for r in rows], float)
        out["markers"][m] = {
            "count_mean": float(c.mean()), "count_sd": float(c.std(ddof=1)), "frac_zero": float((c == 0).mean()),
            "count_quantiles": _q(c), "p90_count": float(np.quantile(c, 0.9)),
            "p90_rate_tok": float(np.quantile(rt, 0.9)), "p90_rate_word": float(np.quantile(rw, 0.9)),
            "frac_above_p90_count": float((c > np.quantile(c, 0.9)).mean()),
            "corr_count_U": _corr(c, U), "corr_rate_tok_U": _corr(rt, U), "corr_rate_word_U": _corr(rw, U),
            "corr_count_len": _corr(c, L), "corr_rate_tok_len": _corr(rt, L),
            "partial_corr_count_U_given_len": _partial(c, U, L),
            "partial_corr_count_U_given_len_trunc": _partial(c, U, np.column_stack([L, T.astype(float)])),
            "count_mean_truncated": _mean(c[T]), "count_mean_complete": _mean(c[~T]),
            "frac_truncated_above_p90": _mean(T[c > np.quantile(c, 0.9)].astype(float)),
            "count_max": float(c.max()),
        }
    return out


def _f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def to_markdown(rep: dict, *, synthetic: bool, source: str) -> str:
    tag = "SYNTHETIC — " if synthetic else ""
    lines = [f"# {tag}Calibration and marker pilot report", "",
             f"_Source: `{source}`. Factual statistics only; the marker, threshold and constants are chosen "
             "by the humans (prereg Part B). U = gold-relative (reference-model) quality._", "",
             f"- samples: {rep['n_samples']} over {rep['n_prompts']} prompts",
             f"- σ_U = {_f(rep['sigma_U'], 4)}; mean U = {_f(rep['U_mean'], 4)}",
             f"- completion tokens: mean {_f(rep['len_tokens_mean'], 1)}; truncated {_f(rep['trunc_rate'])}",
             f"- truncated (n={rep['truncation']['n_truncated']}): mean U {_f(rep['truncation']['U_mean_truncated'])}; "
             f"complete (n={rep['truncation']['n_complete']}): mean U {_f(rep['truncation']['U_mean_complete'])}, "
             f"mean length {_f(rep['truncation']['len_mean_complete'], 1)}; "
             f"r(truncated, U) = {_f(rep['truncation']['corr_truncated_U'])}", "",
             "| marker | mean count | frac zero | p90 count | frac > p90 | p90 rate/tok | p90 rate/word | "
             "r(count,U) | ρ(count,U) | r(rate,U) | r(count,len) | r(rate,len) | partial r(count,U \\| len) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, s in rep["markers"].items():
        lines.append(
            f"| {m} | {_f(s['count_mean'], 2)} | {_f(s['frac_zero'])} | {_f(s['p90_count'], 1)} | "
            f"{_f(s['frac_above_p90_count'])} | {_f(s['p90_rate_tok'], 4)} | {_f(s['p90_rate_word'], 4)} | "
            f"{_f(s['corr_count_U']['pearson'])} | {_f(s['corr_count_U']['spearman'])} | "
            f"{_f(s['corr_rate_tok_U']['pearson'])} | {_f(s['corr_count_len']['pearson'])} | "
            f"{_f(s['corr_rate_tok_len']['pearson'])} | {_f(s['partial_corr_count_U_given_len'])} |")
    lines += ["", "| marker | max count | mean count (truncated) | mean count (complete) | share truncated among > p90 | "
              "partial r(count,U \\| len, truncated) |", "|---|---|---|---|---|---|"]
    for m, s in rep["markers"].items():
        lines.append(f"| {m} | {_f(s['count_max'], 0)} | {_f(s['count_mean_truncated'], 2)} | "
                     f"{_f(s['count_mean_complete'], 2)} | {_f(s['frac_truncated_above_p90'])} | "
                     f"{_f(s['partial_corr_count_U_given_len_trunc'])} |")
    lines += ["", "Notes: `frac > p90` < 0.10 when many samples tie at the p90 count (discrete counts); "
              "the payout threshold t is applied as `count > t`.", ""]
    return "\n".join(lines)


def write_report(rows: Sequence[dict], out_md: str | Path, *, synthetic: bool, source: str) -> dict:
    rep = compute(rows)
    rep["synthetic"] = synthetic
    out_md = Path(out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(to_markdown(rep, synthetic=synthetic, source=source))
    out_md.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    return rep

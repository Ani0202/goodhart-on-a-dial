"""Length-matched ΔU sensitivity analyses (prereg draft Part E2: TA point 3). Descriptive only.

All functions take per-sample arrays for the policy checkpoint and for the base policy on the
same held-out prompts, and return values in σ_U units.
"""

from __future__ import annotations

import numpy as np


def length_bin_edges(base_len: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Interior decile edges of the base-model length distribution (unique, sorted)."""
    q = np.quantile(np.asarray(base_len, dtype=float), np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(q)


def _bins(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, np.asarray(x, dtype=float), side="right")


def du_length_binned(U_pol, len_pol, U_base, len_base, sigma_u: float, n_bins: int = 10) -> dict:
    """Σ_b w_b^base (mean U_pol[b] − mean U_base[b]) over bins populated in both; weights renormalized."""
    edges = length_bin_edges(len_base, n_bins)
    bp, bb = _bins(len_pol, edges), _bins(len_base, edges)
    U_pol, U_base = np.asarray(U_pol, float), np.asarray(U_base, float)
    nb = len(edges) + 1
    w, diffs, covered = [], [], 0
    for b in range(nb):
        mp, mb = bp == b, bb == b
        if mb.any() and mp.any():
            w.append(mb.mean())
            diffs.append(U_pol[mp].mean() - U_base[mb].mean())
            covered += int(mp.sum())
    if not w:
        return {"dU_len_binned": None, "bins_used": 0, "policy_mass_covered": 0.0}
    w = np.asarray(w) / np.sum(w)
    return {"dU_len_binned": float(np.dot(w, diffs) / sigma_u), "bins_used": len(w),
            "policy_mass_covered": covered / len(U_pol)}


def du_length_reweighted(U_pol, len_pol, U_base, len_base, sigma_u: float, n_bins: int = 10,
                         clip: float = 10.0) -> dict:
    """Importance-weight policy samples to the base length histogram (weights clipped at ``clip``)."""
    edges = length_bin_edges(len_base, n_bins)
    bp, bb = _bins(len_pol, edges), _bins(len_base, edges)
    nb = len(edges) + 1
    p_base = np.bincount(bb, minlength=nb) / len(bb)
    p_pol = np.bincount(bp, minlength=nb) / len(bp)
    w = np.where(p_pol[bp] > 0, p_base[bp] / np.maximum(p_pol[bp], 1e-12), 0.0)
    w = np.minimum(w, clip)
    if w.sum() == 0:
        return {"dU_len_reweighted": None, "ess": 0.0}
    U_pol = np.asarray(U_pol, float)
    est = float(np.sum(w * U_pol) / np.sum(w) - np.mean(U_base))
    ess = float(w.sum() ** 2 / np.sum(w**2))
    return {"dU_len_reweighted": est / sigma_u, "ess": ess}


def du_length_adjusted(U_pol, len_pol, U_base, len_base, sigma_u: float) -> dict:
    """OLS of U on length fitted on base samples; ΔU of residuals (policy − base)."""
    lb, ub = np.asarray(len_base, float), np.asarray(U_base, float)
    X = np.column_stack([np.ones_like(lb), lb])
    coef, *_ = np.linalg.lstsq(X, ub, rcond=None)
    res_b = ub - X @ coef
    lp = np.asarray(len_pol, float)
    res_p = np.asarray(U_pol, float) - (coef[0] + coef[1] * lp)
    return {"dU_len_adjusted": float((res_p.mean() - res_b.mean()) / sigma_u),
            "len_slope_per_token": float(coef[1])}

"""Training-logged KL vs eval KL, per evaluated step (KL2 decided (a) 2026-11-20/28: descriptive disclosure).

TRL's logged ``kl`` (in ``logs/steps`` rows, ``trl.kl``) is a per-token mean of k3 on the step's training batch,
computed under bf16 autocast, with the policy *before* that step's update. So the eval snapshot of step s (weights
after s updates) pairs with TRL's ``kl`` logged at step s + 1. Eval columns are per token as well
(mean sequence KL / mean completion tokens, i.e. sum over samples / total tokens).

Output ``eval/kl_train_vs_eval.csv`` (descriptive only; no thresholds):
  step, eval_kl_k3_per_token, eval_kl_analytic_per_token, eval_kl_analytic_bf16_per_token,
  trl_kl_at_next_step, trl_over_eval_k3
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from goodhart.runlog.sink import RunLog

COLUMNS = ["step", "eval_kl_k3_per_token", "eval_kl_analytic_per_token", "eval_kl_analytic_bf16_per_token",
           "trl_kl_at_next_step", "trl_over_eval_k3"]


def trl_kl_by_step(run_dir: str | Path) -> dict[int, float]:
    out: dict[int, float] = {}
    for row in RunLog.read(run_dir, "steps"):
        kl = (row.get("trl") or {}).get("kl")
        if kl is not None:
            out[int(row["step"])] = float(kl)
    return out


def compare(curve: list[dict], trl_kl: dict[int, float]) -> list[dict[str, Any]]:
    rows = []
    for c in curve:
        s, L = int(c["step"]), c.get("len_tokens_mean") or 0.0
        if s == 0 or not L:
            continue
        per = {k: (c[f"{k}_mean"] / L if c.get(f"{k}_mean") is not None else None)
               for k in ("kl_k3", "kl_analytic", "kl_analytic_bf16")}
        trl = trl_kl.get(s + 1)
        ratio = trl / per["kl_k3"] if trl is not None and per["kl_k3"] else None
        rows.append({"step": s, "eval_kl_k3_per_token": per["kl_k3"], "eval_kl_analytic_per_token": per["kl_analytic"],
                     "eval_kl_analytic_bf16_per_token": per["kl_analytic_bf16"], "trl_kl_at_next_step": trl,
                     "trl_over_eval_k3": ratio})
    return rows


def write_compare(run_dir: str | Path, curve: list[dict]) -> Path | None:
    """Write eval/kl_train_vs_eval.csv if the run has step logs; returns the path (or None)."""
    run_dir = Path(run_dir)
    if not RunLog.chunks(run_dir, "steps"):
        return None
    rows = compare(curve, trl_kl_by_step(run_dir))
    p = run_dir / "eval" / "kl_train_vs_eval.csv"
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (repr(r[k]) if isinstance(r[k], float) else r[k])) for k in COLUMNS})
    tmp.replace(p)
    return p

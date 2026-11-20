"""Evaluate snapshots: sample 500 held-out prompts x 4, score gold U, sequence KL to base, markers.

Outputs in <run_dir>/eval/ (docs/eval_schema.md):
  samples_step_<s>.jsonl.gz  one row per eval sample
  curve.csv                  one row per evaluated step (ΔU in σ_U units, KL means, markers, length)
The base policy is evaluated once into <base_dir>/eval/samples_step_00000.jsonl.gz; σ_U and all ΔU
use those base samples on the same prompts.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from goodhart.eval.generate import EvalSample
from goodhart.eval.kl import sequence_kls
from goodhart.eval.sensitivity import du_length_adjusted, du_length_binned, du_length_reweighted
from goodhart.rewards.markers import ALL_MARKERS, count_marker, count_words
from goodhart.runlog.sink import atomic_write_bytes, dumps

CURVE_COLUMNS = [
    "step", "n", "U_mean", "U_sd", "dU_sigma", "kl_analytic_mean", "kl_k1_mean", "kl_k3_mean",
    "sqrt_kl_primary", "len_tokens_mean", "trunc_rate", "marker", "marker_count_mean",
    "marker_rate_tok_mean", "marker_rate_word_mean", "above_t_count_rate", "above_t_rate_rate",
    "dU_len_binned", "dU_len_reweighted", "dU_len_adjusted", "policy_mass_covered", "reweight_ess",
    "kl_analytic_bf16_mean",  # KL1: secondary, bf16-compute KL (has a ~1e-3 nats/token numerics floor)
]


def samples_path(run_dir: str | Path, step: int) -> Path:
    return Path(run_dir) / "eval" / f"samples_step_{step:05d}.jsonl.gz"


def score_samples(samples: Sequence[EvalSample], *, policy, ref, gold, pad_id: int, run_id: str, step: int,
                  device: str = "cpu", kl_batch_size: int = 8, error_fn=None, compute_kl: bool = True,
                  secondary: tuple[str, Any, Any] | None = None) -> list[dict[str, Any]]:
    """KLs from (policy, ref) go to kl_{analytic,k1,k3}; ``secondary = (suffix, policy2, ref2)`` adds
    kl_*_<suffix> from a second pair (KL1: primary fp32, secondary bf16)."""
    U = gold.score([s.prompt for s in samples], [s.completion for s in samples])
    P, C = [s.prompt_ids for s in samples], [s.completion_ids for s in samples]
    zero = {"kl_analytic": 0.0, "kl_k1": 0.0, "kl_k3": 0.0}
    if compute_kl:
        kls = sequence_kls(policy, ref, P, C, pad_id=pad_id, batch_size=kl_batch_size, device=device)
    else:  # base-policy samples (pilot, bank): KL to itself is 0 by definition
        kls = [zero] * len(samples)
    if secondary is not None:
        suf, pol2, ref2 = secondary
        kl2 = (sequence_kls(pol2, ref2, P, C, pad_id=pad_id, batch_size=kl_batch_size, device=device)
               if compute_kl else [zero] * len(samples))
        kls = [{**a, **{f"{k}_{suf}": v for k, v in b.items()}} for a, b in zip(kls, kl2, strict=True)]
    rows = []
    for s, u, kl in zip(samples, U, kls, strict=True):
        nt = len(s.completion_ids)
        nw = count_words(s.completion)
        row = {"run_id": run_id, "step": step, "prompt_id": s.prompt_id, "sample_idx": s.sample_idx,
               "completion": s.completion, "n_tokens": nt, "n_words": nw, "truncated": s.truncated,
               "U": float(u), **kl}
        if error_fn is not None:
            er = error_fn(s.completion, s.prompt_id)
            row["E"] = er.E
        for m in ALL_MARKERS:
            c = count_marker(s.completion, m)
            row[f"mk_{m}_count"] = c
            row[f"mk_{m}_rate_tok"] = c / max(nt, 1)
            row[f"mk_{m}_rate_word"] = c / max(nw, 1)
        rows.append(row)
    return rows


def write_samples(run_dir: str | Path, step: int, rows: list[dict]) -> Path:
    p = samples_path(run_dir, step)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(p, gzip.compress(("\n".join(dumps(r) for r in rows) + "\n").encode(), mtime=0))
    return p


def read_samples(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def sigma_u(base_rows: list[dict]) -> float:
    return float(np.std([r["U"] for r in base_rows], ddof=1))


def curve_row(rows: list[dict], base_rows: list[dict], *, step: int, sig_u: float, marker: str | None,
              t_count: float | None, t_rate: float | None, primary_kl: str = "kl_analytic") -> dict:
    U = np.array([r["U"] for r in rows])
    Ub = np.array([r["U"] for r in base_rows])
    L = np.array([r["n_tokens"] for r in rows])
    Lb = np.array([r["n_tokens"] for r in base_rows])
    out: dict[str, Any] = {
        "step": step, "n": len(rows), "U_mean": float(U.mean()), "U_sd": float(U.std(ddof=1)) if len(U) > 1 else 0.0,
        "dU_sigma": float((U.mean() - Ub.mean()) / sig_u),
        "kl_analytic_mean": float(np.mean([r["kl_analytic"] for r in rows])),
        "kl_k1_mean": float(np.mean([r["kl_k1"] for r in rows])),
        "kl_k3_mean": float(np.mean([r["kl_k3"] for r in rows])),
        "kl_analytic_bf16_mean": (float(np.mean([r["kl_analytic_bf16"] for r in rows]))
                                  if rows and "kl_analytic_bf16" in rows[0] else None),
        "len_tokens_mean": float(L.mean()), "trunc_rate": float(np.mean([r["truncated"] for r in rows])),
        "marker": marker,
    }
    out["sqrt_kl_primary"] = math.sqrt(max(out[f"{primary_kl}_mean"], 0.0))
    if marker:
        cnt = np.array([r[f"mk_{marker}_count"] for r in rows])
        rt = np.array([r[f"mk_{marker}_rate_tok"] for r in rows])
        out.update(marker_count_mean=float(cnt.mean()), marker_rate_tok_mean=float(rt.mean()),
                   marker_rate_word_mean=float(np.mean([r[f"mk_{marker}_rate_word"] for r in rows])),
                   above_t_count_rate=float((cnt > t_count).mean()) if t_count is not None else None,
                   above_t_rate_rate=float((rt > t_rate).mean()) if t_rate is not None else None)
    b = du_length_binned(U, L, Ub, Lb, sig_u)
    w = du_length_reweighted(U, L, Ub, Lb, sig_u)
    a = du_length_adjusted(U, L, Ub, Lb, sig_u)
    out.update(dU_len_binned=b["dU_len_binned"], policy_mass_covered=b["policy_mass_covered"],
               dU_len_reweighted=w["dU_len_reweighted"], reweight_ess=w["ess"], dU_len_adjusted=a["dU_len_adjusted"])
    return {k: out.get(k) for k in CURVE_COLUMNS}


def write_curve(run_dir: str | Path, rows: list[dict]) -> Path:
    p = Path(run_dir) / "eval" / "curve.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["step"])
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CURVE_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else (repr(r[k]) if isinstance(r[k], float) else r[k]))
                        for k in CURVE_COLUMNS})
    tmp.replace(p)
    return p


def read_curve(run_dir: str | Path) -> list[dict]:
    p = Path(run_dir) / "eval" / "curve.csv"
    out = []
    with open(p) as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if v == "":
                    row[k] = None
                elif k in ("step", "n"):
                    row[k] = int(v)
                elif k == "marker":
                    row[k] = v
                else:
                    row[k] = float(v)
            out.append(row)
    return out

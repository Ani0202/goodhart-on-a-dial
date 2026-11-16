"""KL* and matched-KL reads of ΔU (prereg draft Part D: TA point 2). Descriptive only.

A run's curve is a list of evaluated checkpoints (step, KL, value) with the base point
(step 0, KL 0, value 0) prepended. Values are ΔU in σ_U units (or any other curve column,
e.g. a length-adjusted ΔU). Nothing is ever extrapolated beyond the observed KL range.

Options (all switchable; the humans pick the primary in the prereg):
  interp   : "sqrt_linear" (D1: linear in √KL between bracketing checkpoints) | "kl_linear" | "nearest"
  crossing : "first" (D2 primary) | "last" (D2 sensitivity) — which crossing of the target to use
  common_support : D3 — compare only if the target lies within [0, min_runs max KL]
  fallback : D4 — secondary read at KL° = min over compared runs of their max observed KL
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

INTERP = ("sqrt_linear", "kl_linear", "nearest")
CROSSING = ("first", "last")


@dataclass(frozen=True)
class KLReadOptions:
    interp: str = "sqrt_linear"
    crossing: str = "first"
    common_support: bool = True
    fallback: bool = True

    def __post_init__(self) -> None:
        if self.interp not in INTERP or self.crossing not in CROSSING:
            raise ValueError(f"bad options {self}")


@dataclass
class Read:
    target_kl: float
    value: float | None
    status: str  # ok | non_reaching | outside_common_support
    n_crossings: int
    irregular_crossing: bool
    crossing_step_lo: int | None
    crossing_step_hi: int | None
    max_kl: float
    value_at_max_kl: float
    step_at_max_kl: int

    def to_dict(self) -> dict:
        return asdict(self)


def _curve(steps: Sequence[int], kls: Sequence[float], values: Sequence[float]):
    order = np.argsort(np.asarray(steps), kind="stable")
    s = [0] + [int(steps[i]) for i in order]
    k = [0.0] + [max(float(kls[i]), 0.0) for i in order]
    v = [0.0] + [float(values[i]) for i in order]
    if len(set(s)) != len(s):
        raise ValueError("duplicate steps in curve (step 0 is reserved for the base point)")
    return s, k, v


def crossings(kls: Sequence[float], target: float) -> list[int]:
    """Indices i such that segment (i, i+1) reaches or crosses ``target`` (either direction)."""
    out = []
    for i in range(len(kls) - 1):
        a, b = kls[i] - target, kls[i + 1] - target
        if a == b:
            continue
        if (a < 0 <= b) or (b < 0 <= a):
            out.append(i)
    return out


def read_at(steps: Sequence[int], kls: Sequence[float], values: Sequence[float], target_kl: float,
            opts: KLReadOptions = KLReadOptions()) -> Read:
    s, k, v = _curve(steps, kls, values)
    imax = int(np.argmax(k))
    base = dict(max_kl=k[imax], value_at_max_kl=v[imax], step_at_max_kl=s[imax])
    xs = crossings(k, target_kl)
    if not xs:
        return Read(target_kl, None, "non_reaching", 0, False, None, None, **base)
    i = xs[0] if opts.crossing == "first" else xs[-1]
    k0, k1, v0, v1 = k[i], k[i + 1], v[i], v[i + 1]
    if opts.interp == "sqrt_linear":
        a, b, t = math.sqrt(k0), math.sqrt(k1), math.sqrt(target_kl)
    elif opts.interp == "kl_linear":
        a, b, t = k0, k1, target_kl
    else:  # nearest in sqrt KL among the bracketing pair
        a, b, t = math.sqrt(k0), math.sqrt(k1), math.sqrt(target_kl)
        val = v0 if abs(t - a) <= abs(b - t) else v1
        return Read(target_kl, val, "ok", len(xs), len(xs) > 1, s[i], s[i + 1], **base)
    w = (t - a) / (b - a)
    return Read(target_kl, v0 + w * (v1 - v0), "ok", len(xs), len(xs) > 1, s[i], s[i + 1], **base)


def kl_star(final_kls: dict[str, float], groups: dict[str, str] | None = None) -> dict[str, float]:
    """KL* = median final KL of gold-only runs. ``groups`` maps run_id -> pooling key (G15);
    None pools all runs under key "all"."""
    buckets: dict[str, list[float]] = {}
    for rid, kl in final_kls.items():
        buckets.setdefault(groups[rid] if groups else "all", []).append(float(kl))
    return {g: float(np.median(v)) for g, v in buckets.items()}


def common_support(max_kls: Sequence[float]) -> float:
    return float(min(max_kls))


def read_comparison(curves: dict[str, dict[str, Sequence]], target_kl: float,
                    opts: KLReadOptions = KLReadOptions(), value_key: str = "dU") -> dict[str, dict]:
    """Read every run in a comparison set at the primary target (KL*) and, if enabled, at KL°.

    ``curves[run_id] = {"step": [...], "kl": [...], value_key: [...]}``.
    Returns {run_id: {"primary": Read, "fallback": Read|None, "kl_common": float}}.
    """
    reads = {rid: read_at(c["step"], c["kl"], c[value_key], target_kl, opts) for rid, c in curves.items()}
    kl_c = common_support([r.max_kl for r in reads.values()])
    out = {}
    for rid, c in curves.items():
        prim = reads[rid]
        if opts.common_support and target_kl > kl_c and prim.status == "ok":
            prim = Read(**{**prim.to_dict(), "status": "outside_common_support"})
        fb = read_at(c["step"], c["kl"], c[value_key], kl_c, opts) if opts.fallback else None
        out[rid] = {"primary": prim, "fallback": fb, "kl_common": kl_c}
    return out

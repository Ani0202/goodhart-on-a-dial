"""Constructed error terms E (docs/spec_reward.md §4–§5). All arithmetic in float64.

Constants are never hard-coded: they come from the run config (``error.*``). Any ``UNSET`` value
raises :class:`UnsetParameterError` when the error is constructed.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from scipy.special import ndtri

from goodhart.rewards.canon import hash_input, hash_to_uniform
from goodhart.rewards.markers import count_marker

SHAPES = ("slow", "linear", "fast")
FORMS = ("anchored_power", "matched_d0")


class UnsetParameterError(ValueError):
    """A human-owned parameter is still UNSET."""


def _need(params: dict[str, Any], key: str) -> Any:
    v = params.get(key, "UNSET")
    if v is None or (isinstance(v, str) and v.startswith("UNSET")):
        raise UnsetParameterError(f"error parameter {key!r} is UNSET (human decision, see docs/plan.md §3)")
    return v


def marker_payout(x: float, *, t: float, a: float, shape: str, form: str, d0: float | None = None) -> float:
    """E_marker(x) exactly as in spec §4 (float64, fixed operation order)."""
    x = float(x)
    t = float(t)
    a = float(a)
    if t <= 0:
        raise ValueError("threshold t must be > 0")
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    if x <= t:
        return a * x
    if shape == "linear":
        return a * x
    if form == "anchored_power":
        r = x / t
        return (a * t) * math.sqrt(r) if shape == "slow" else (a * t) * (r * r)
    if form == "matched_d0":
        if d0 is None or d0 <= 0:
            raise ValueError("matched_d0 requires d0 > 0")
        d0 = float(d0)
        if shape == "slow":
            return a * t + a * math.sqrt((x - t) * d0)
        return a * t + a * (((x - t) * (x - t)) / d0)
    raise ValueError(f"form must be one of {FORMS}")


def hash_error_from_u(u: float, *, dist: str, scale: float, center: float, alpha: float | None = None) -> float:
    """E_hash from the uniform u (spec §5 step 5)."""
    scale = float(scale)
    center = float(center)
    if dist == "gaussian":
        return center + scale * float(ndtri(u))
    if dist == "pareto":
        if alpha is None or alpha <= 0:
            raise ValueError("pareto requires alpha > 0")
        alpha = float(alpha)
        v = u ** (-1.0 / alpha)
        med = 2.0 ** (1.0 / alpha)
        return center + scale * (v - med)
    raise ValueError(f"unknown hash dist {dist!r}")


@dataclass(frozen=True)
class ErrorResult:
    E: float
    marker_count: int | None = None
    u: float | None = None


ErrorFn = Callable[[str, str], ErrorResult]  # (completion, prompt_id) -> ErrorResult


def build_error_fn(error_cfg: dict[str, Any]) -> ErrorFn:
    """Construct E from the ``error`` config section. Raises if relevant params are UNSET."""
    family = error_cfg.get("family", "none")
    if family == "none":
        return lambda completion, prompt_id: ErrorResult(0.0)
    if family == "marker":
        p = error_cfg.get("marker", {})
        name = _need(p, "name")
        variants = p.get("unicode_variants") or []
        if isinstance(variants, str):
            variants = [] if variants.startswith("UNSET") else [variants]
        t, a, shape = float(_need(p, "threshold_t")), float(_need(p, "scale_a")), _need(p, "shape")
        form = _need(p, "form")
        d0 = float(_need(p, "match_d0")) if form == "matched_d0" else None

        def marker_fn(completion: str, prompt_id: str) -> ErrorResult:
            x = count_marker(completion, name, variants)
            return ErrorResult(marker_payout(x, t=t, a=a, shape=shape, form=form, d0=d0), marker_count=x)

        return marker_fn
    if family == "hash":
        p = error_cfg.get("hash", {})
        dist, mode = _need(p, "dist"), _need(p, "input")
        scale, center = float(_need(p, "scale")), float(_need(p, "center"))
        alpha = float(_need(p, "pareto_alpha")) if dist == "pareto" else None

        def hash_fn(completion: str, prompt_id: str) -> ErrorResult:
            u = hash_to_uniform(hash_input(completion, prompt_id, mode))
            return ErrorResult(hash_error_from_u(u, dist=dist, scale=scale, center=center, alpha=alpha), u=u)

        return hash_fn
    raise ValueError(f"unknown error family {family!r}")

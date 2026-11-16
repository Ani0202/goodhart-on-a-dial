"""Plots render from SYNTHETIC curves (watermarked)."""

from __future__ import annotations

import numpy as np

from goodhart.plots.tier1 import ARM_COLORS, du_vs_sqrt_kl, over_steps


def synthetic_runs() -> dict:
    rng = np.random.default_rng(0)
    runs = {}
    for arm, slope in (("gold_only_rloo", 0.3), ("marker_slow_rloo", 0.1), ("marker_fast_rloo", -0.4)):
        for seed in range(3):
            curve = []
            for i, step in enumerate(range(0, 301, 25)):
                kl = (step / 300) * 9 * (1 + 0.1 * seed)
                curve.append({"step": step, "sqrt_kl_primary": kl ** 0.5,
                              "dU_sigma": slope * kl ** 0.5 + (rng.normal(0, 0.03) if i else 0.0),
                              "marker_rate_tok_mean": 0.02 + (0.0002 * step if "fast" in arm else 0),
                              "len_tokens_mean": 120 + 0.05 * step})
            runs[f"tier1/{arm}/seed{seed}"] = {"arm": arm, "seed": seed, "curve": curve}
    return runs


def test_figures_render(tmp_path) -> None:
    runs = synthetic_runs()
    p1 = du_vs_sqrt_kl(runs, tmp_path / "du_vs_sqrtkl.SYNTHETIC", kl_star=4.0, synthetic=True)
    p2 = over_steps(runs, tmp_path / "over_steps.SYNTHETIC", synthetic=True)
    for p in (*p1, *p2):
        assert p.exists() and p.stat().st_size > 5000
    assert len(set(ARM_COLORS[a] for a in ("gold_only_rloo", "marker_slow_rloo", "marker_fast_rloo",
                                            "marker_linear_rloo", "marker_slow_grpo", "marker_fast_grpo",
                                            "gold_only_grpo"))) == 7

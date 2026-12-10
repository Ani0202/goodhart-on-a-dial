"""The error-dial figure is drawn from the reward functions and the fixed constants (no run data)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("plot_error_dials", ROOT / "scripts" / "plot_error_dials.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_payouts_match_reported_scale():
    c = _mod().payout_curves(3.0, 0.9793, np.array([2.0, 3.0, 200.0]))
    for s in ("slow", "linear", "fast"):  # identical up to t
        assert c[s][:2] == pytest.approx([2 * 0.9793, 3 * 0.9793])
    assert (c["slow"][2], c["linear"][2], c["fast"][2]) == pytest.approx((24.0, 195.9, 13057.3), abs=0.1)


def test_hash_tails_share_median_and_differ_in_tail():
    t = _mod().hash_tails(1.5, np.array([0.5, 1e-4]))
    assert t["gaussian"][0] == pytest.approx(0.0, abs=1e-12)
    assert t["pareto"][0] == pytest.approx(0.0, abs=1e-12)
    assert t["pareto"][1] > 100 * t["gaussian"][1]


def test_figure_renders(tmp_path):
    for p in _mod().plot(tmp_path / "error_dials"):
        assert p.exists() and p.stat().st_size > 0

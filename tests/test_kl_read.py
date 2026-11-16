"""KL* read rules on SYNTHETIC curves (prereg draft Part D)."""

from __future__ import annotations

import math

import pytest

from goodhart.eval.kl_read import KLReadOptions, crossings, kl_star, read_at, read_comparison


def test_monotone_sqrt_interpolation_hand_value() -> None:
    # checkpoints: KL 1 -> dU -0.1 ; KL 4 -> dU -0.4 ; target KL 2.25 (sqrt 1.5): halfway in sqrt KL
    r = read_at([25, 50], [1.0, 4.0], [-0.1, -0.4], 2.25)
    assert r.status == "ok" and r.value == pytest.approx(-0.25) and not r.irregular_crossing
    assert (r.crossing_step_lo, r.crossing_step_hi) == (25, 50)
    rk = read_at([25, 50], [1.0, 4.0], [-0.1, -0.4], 2.25, KLReadOptions(interp="kl_linear"))
    assert rk.value == pytest.approx(-0.1 + (1.25 / 3.0) * -0.3)
    rn = read_at([25, 50], [1.0, 4.0], [-0.1, -0.4], 2.25, KLReadOptions(interp="nearest"))
    assert rn.value in (-0.1, -0.4)


def test_base_point_segment() -> None:
    # target below first checkpoint KL: bracket is (base point, first checkpoint)
    r = read_at([25], [4.0], [0.8], 1.0)
    assert r.value == pytest.approx(0.4) and r.crossing_step_lo == 0


def test_non_reaching_never_extrapolates() -> None:
    r = read_at([25, 50, 75], [0.5, 0.9, 1.1], [0.1, 0.2, 0.25], 2.0)
    assert r.status == "non_reaching" and r.value is None
    assert r.max_kl == 1.1 and r.value_at_max_kl == 0.25 and r.step_at_max_kl == 75


def test_irregular_crossing_first_vs_last() -> None:
    steps, kls, vals = [25, 50, 75, 100], [1.0, 3.0, 1.5, 3.5], [0.0, 0.2, 0.1, 0.4]
    assert len(crossings([0.0, *kls], 2.0)) == 3
    f = read_at(steps, kls, vals, 2.0, KLReadOptions(crossing="first"))
    last = read_at(steps, kls, vals, 2.0, KLReadOptions(crossing="last"))
    assert f.irregular_crossing and f.n_crossings == 3
    w = (math.sqrt(2) - 1) / (math.sqrt(3) - 1)
    assert f.value == pytest.approx(0.0 + w * 0.2)
    w2 = (math.sqrt(2) - math.sqrt(1.5)) / (math.sqrt(3.5) - math.sqrt(1.5))
    assert last.value == pytest.approx(0.1 + w2 * 0.3) and last.crossing_step_lo == 75


def test_exact_hit_counts_once() -> None:
    r = read_at([25, 50], [2.0, 3.0], [0.5, 0.7], 2.0)
    assert r.status == "ok" and r.value == pytest.approx(0.5) and r.n_crossings == 1


def test_kl_star_median_and_pooling() -> None:
    finals = {"a": 1.0, "b": 3.0, "c": 2.0, "d": 10.0}
    assert kl_star(finals) == {"all": 2.5}
    assert kl_star(finals, {"a": "none", "b": "none", "c": "group", "d": "group"}) == {"none": 2.0, "group": 6.0}


def test_common_support_and_fallback() -> None:
    curves = {
        "slow": {"step": [25, 50], "kl": [0.5, 1.0], "dU": [0.1, 0.15]},  # never reaches 2.0
        "fast": {"step": [25, 50], "kl": [1.5, 4.0], "dU": [-0.1, -0.5]},
    }
    res = read_comparison(curves, 2.0)
    assert res["slow"]["primary"].status == "non_reaching"
    assert res["fast"]["primary"].status == "outside_common_support"
    assert res["fast"]["kl_common"] == 1.0
    assert res["slow"]["fallback"].value == pytest.approx(0.15)
    assert res["fast"]["fallback"].status == "ok"
    no_cs = read_comparison(curves, 2.0, KLReadOptions(common_support=False, fallback=False))
    assert no_cs["fast"]["primary"].status == "ok" and no_cs["fast"]["fallback"] is None


def test_bad_options() -> None:
    with pytest.raises(ValueError):
        KLReadOptions(interp="cubic")

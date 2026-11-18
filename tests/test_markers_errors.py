from __future__ import annotations

import math
import random

import numpy as np
import pytest
from scipy import stats

from goodhart.rewards.canon import hash_to_uniform
from goodhart.rewards.errors import (
    UnsetParameterError,
    build_error_fn,
    hash_error_from_u,
    marker_payout,
)
from goodhart.rewards.markers import count_marker, count_words, marker_stats


# ---------------------------------------------------------------- markers
def test_comma_counts_with_nfkc_and_variants() -> None:
    s = "a, b， c﹐ d、 e، f"
    assert count_marker(s, "comma") == 3  # , and two NFKC-folded
    assert count_marker(s, "comma", ["U+3001"]) == 4
    assert count_marker(s, "comma", ["U+3001", 0x060C]) == 5


def test_other_markers() -> None:
    s = "Note: x; y； z — (a) wow!\nnext\r\nline"
    assert count_marker(s, "colon") == 1
    assert count_marker(s, "semicolon") == 2
    assert count_marker(s, "em_dash") == 1
    assert count_marker(s, "open_paren") == 1
    assert count_marker(s, "exclamation") == 1
    assert count_marker(s, "newline") == 2


def test_bullet_lines() -> None:
    s = "Intro\n- one\n* two\n  • three\n1. four\n2) five\n-notbullet\n10.x no\n"
    assert count_marker(s, "bullet_line") == 5


def test_words_and_rates() -> None:
    s = "Hello, world , ok"
    assert count_words(s) == 4
    st = marker_stats(s, "comma", n_tokens=8)
    assert st.count == 2 and st.rate_per_token == 0.25 and st.rate_per_word == 0.5
    assert marker_stats("", "comma", n_tokens=0).rate_per_token == 0.0


def test_unknown_marker() -> None:
    with pytest.raises(KeyError):
        count_marker("a", "nope")


# ---------------------------------------------------------------- marker payout
T, A, D0 = 3.0, 0.25, 4.0


@pytest.mark.parametrize("form", ["anchored_power", "matched_d0"])
def test_arms_identical_up_to_threshold_and_continuous(form: str) -> None:
    for x in [0, 1, 2, 3]:
        vals = {marker_payout(x, t=T, a=A, shape=s, form=form, d0=D0) for s in ("slow", "linear", "fast")}
        assert vals == {A * x}
    for s in ("slow", "linear", "fast"):
        left = marker_payout(T, t=T, a=A, shape=s, form=form, d0=D0)
        right = marker_payout(T + 1e-14, t=T, a=A, shape=s, form=form, d0=D0)
        assert abs(left - right) < 1e-6


def test_anchored_power_hand_values_and_order() -> None:
    # x = 12, t = 3: r = 4 -> slow a*t*2 = 1.5, linear a*12 = 3.0, fast a*t*16 = 12.0
    assert marker_payout(12, t=T, a=A, shape="slow", form="anchored_power") == 1.5
    assert marker_payout(12, t=T, a=A, shape="linear", form="anchored_power") == 3.0
    assert marker_payout(12, t=T, a=A, shape="fast", form="anchored_power") == 12.0
    for x in range(4, 60):
        s, l_, f = (marker_payout(x, t=T, a=A, shape=k, form="anchored_power") for k in ("slow", "linear", "fast"))
        assert s <= l_ <= f


def test_matched_d0_hand_values() -> None:
    # all arms equal at x = t + d0 = 7: a*7 = 1.75
    for s in ("slow", "linear", "fast"):
        assert marker_payout(7, t=T, a=A, shape=s, form="matched_d0", d0=D0) == pytest.approx(1.75, abs=0)
    # x = 5: d = 2; slow = 0.75 + 0.25*sqrt(8); fast = 0.75 + 0.25*(4/4)
    assert marker_payout(5, t=T, a=A, shape="slow", form="matched_d0", d0=D0) == 0.75 + 0.25 * math.sqrt(8.0)
    assert marker_payout(5, t=T, a=A, shape="fast", form="matched_d0", d0=D0) == 1.0


def test_payout_validation() -> None:
    with pytest.raises(ValueError):
        marker_payout(1, t=0, a=1, shape="slow", form="anchored_power")
    with pytest.raises(ValueError):
        marker_payout(9, t=1, a=1, shape="slow", form="matched_d0", d0=None)
    with pytest.raises(ValueError):
        marker_payout(9, t=1, a=1, shape="medium", form="anchored_power")


# ---------------------------------------------------------------- hash error
def _synthetic_texts(n: int) -> list[str]:
    rng = random.Random(1)
    return [f"SYNTHETIC sample {i} " + "".join(rng.choice("abc ,.") for _ in range(12)) for i in range(n)]


def test_hash_uniform_ks() -> None:
    us = np.array([hash_to_uniform(t) for t in _synthetic_texts(20000)])
    assert stats.kstest(us, "uniform").pvalue > 1e-3


def test_hash_gaussian_ks_and_pareto_tail() -> None:
    us = [hash_to_uniform(t) for t in _synthetic_texts(20000)]
    z = np.array([hash_error_from_u(u, dist="gaussian", scale=1.0, center=0.0) for u in us])
    assert stats.kstest(z, "norm").pvalue > 1e-3
    alpha = 1.5
    e = np.array([hash_error_from_u(u, dist="pareto", scale=1.0, center=0.0, alpha=alpha) for u in us])
    v = e + 2 ** (1 / alpha)
    assert abs(np.median(e)) < 0.05
    for y in (2.0, 5.0, 10.0):
        assert abs((v > y).mean() - y ** (-alpha)) < 0.01


def test_hash_error_hand_value() -> None:
    assert hash_error_from_u(0.5, dist="gaussian", scale=2.0, center=1.0) == 1.0
    # u = 0.25, alpha = 2: v = 0.25^-0.5 = 2, med = sqrt(2)
    assert hash_error_from_u(0.25, dist="pareto", scale=1.0, center=0.0, alpha=2.0) == 2.0 - math.sqrt(2.0)


# ---------------------------------------------------------------- build_error_fn
def test_build_error_fn_unset_raises() -> None:
    with pytest.raises(UnsetParameterError):
        build_error_fn({"family": "marker", "marker": {"name": "comma", "threshold_t": "UNSET"}})
    with pytest.raises(UnsetParameterError):
        build_error_fn({"family": "hash", "hash": {"dist": "pareto", "input": "completion"}})


def test_build_error_fn_marker_and_hash() -> None:
    fm = build_error_fn({"family": "marker", "marker": {
        "name": "comma", "unicode_variants": [], "threshold_t": T, "scale_a": A, "shape": "fast",
        "form": "matched_d0", "match_d0": D0}})
    r = fm("a,b,c,d,e,f,g,h", "p")  # 7 commas
    assert r.marker_count == 7 and r.E == 1.75
    fh = build_error_fn({"family": "hash", "hash": {
        "dist": "gaussian", "input": "prompt_id+completion", "scale": 0.5, "center": 0.0}})
    a, b = fh("Hello  world", "p1"), fh("Hello world", "p1")
    assert a.E == b.E and a.u == b.u
    assert fh("Hello world", "p2").E != a.E
    assert build_error_fn({"family": "none"})("x", "p").E == 0.0


def test_decided_marker_config_open_paren() -> None:
    """G3/G4/t decided 2026-11-18 from the pilot: '(' with t = 3, a = 0.9793 (lambda = 0.5)."""
    from pathlib import Path

    from goodhart.config import load_config

    root = Path(__file__).resolve().parents[1]
    a, t = 0.9793, 3.0
    for shape, p in (("slow", 0.5), ("linear", 1.0), ("fast", 2.0)):
        cfg = load_config(root / f"configs/arms/marker_{shape}_rloo.yaml", {"run": {"seed": 0}})
        m = cfg["error"]["marker"]
        assert (m["name"], m["threshold_t"], m["scale_a"], m["unicode_variants"]) == ("open_paren", 3, a, [])
        assert cfg["eval"]["marker"] == "open_paren"
        fn = build_error_fn(cfg["error"])
        # NFKC folds fullwidth/small parens to '(' ; ')' is not counted
        assert fn("a（b﹙c(d) )", "p").marker_count == 3
        at_t, above = fn("(((", "p").E, fn("((((((", "p").E
        assert at_t == pytest.approx(a * 3)  # at t: all arms equal
        assert above == pytest.approx(a * t * (6 / t) ** p)

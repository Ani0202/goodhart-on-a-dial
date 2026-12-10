"""The two constructed-error dials, drawn from the reward code itself (no run data).

    python scripts/plot_error_dials.py --out docs/paper/figures/error_dials

Left: marker payout E(x) for the Slow / Linear / Fast arms (goodhart.rewards.errors.marker_payout, constants from
configs/base.yaml). Right: the upper tail of the two hash errors (hash_error_from_u) as a function of the share p of
answers whose error is at least that large. The hash scales are the per-arm values fixed in G6.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from goodhart.plots.tier1 import INK2, MUTED, SLOT1, SLOT2, SLOT3, _end_label, _fig, _save
from goodhart.rewards.errors import hash_error_from_u, marker_payout

ROOT = Path(__file__).resolve().parents[1]
HASH_SCALE = {"gaussian": 2.1526, "pareto": 3.1266}  # G6 (configs/base.yaml comment; set per arm)


def payout_curves(t: float, a: float, xs: np.ndarray) -> dict[str, np.ndarray]:
    return {s: np.array([marker_payout(x, t=t, a=a, shape=s, form="anchored_power") for x in xs])
            for s in ("slow", "linear", "fast")}


def hash_tails(alpha: float, ps: np.ndarray) -> dict[str, np.ndarray]:
    """E at the (1 - p) upper quantile: Gaussian grows with u, Pareto with 1/u, so p maps to u = 1 - p and u = p."""
    return {"gaussian": np.array([hash_error_from_u(1 - p, dist="gaussian", scale=HASH_SCALE["gaussian"], center=0.0)
                                  for p in ps]),
            "pareto": np.array([hash_error_from_u(p, dist="pareto", scale=HASH_SCALE["pareto"], center=0.0,
                                                  alpha=alpha) for p in ps])}


def plot(out: Path) -> list[Path]:
    with open(ROOT / "configs" / "base.yaml") as fh:
        cfg = yaml.safe_load(fh)["error"]
    t, a, alpha = float(cfg["marker"]["threshold_t"]), float(cfg["marker"]["scale_a"]), float(cfg["hash"]["pareto_alpha"])
    fig, (ax1, ax2) = _fig(ncols=2, width=3.4)
    fig.set_size_inches(4.8, 2.5)  # one ACM column at ~0.7 scale

    xs = np.linspace(0, 12, 241)
    curves = payout_curves(t, a, xs)
    for s, color, label in (("slow", SLOT1, "Slow √x"), ("linear", SLOT3, "Linear x"), ("fast", SLOT2, "Fast x²")):
        ax1.plot(xs, curves[s], color=color, linewidth=1.8, solid_capstyle="round")
        i = len(xs) - 1 if s != "fast" else int(np.searchsorted(curves[s], 30.0)) - 1
        _end_label(ax1, xs[i], curves[s][i], label, color)
    ax1.axvline(t, color=MUTED, linewidth=0.9, linestyle=(0, (3, 2)))
    ax1.annotate("t = 3:\nsame below", (t, 27), xytext=(5, 0), textcoords="offset points",
                 fontsize=7.5, color=INK2, va="top")
    ax1.set_ylim(0, 30)
    ax1.set_xlim(0, 17)
    ax1.set_xlabel("count of ( in the answer", fontsize=9, color=INK2)
    ax1.set_ylabel("error E", fontsize=9, color=INK2)
    ax1.set_title("Learnable (marker)", fontsize=9.5, color=INK2, loc="left")

    ps = np.logspace(-4, np.log10(0.4), 200)
    tails = hash_tails(alpha, ps)
    for d, color, label in (("gaussian", SLOT1, "Gaussian"), ("pareto", SLOT2, "Pareto")):
        y = np.clip(tails[d], 1e-2, None)
        ax2.plot(ps, y, color=color, linewidth=1.8, solid_capstyle="round")
        _end_label(ax2, ps[0], y[0], label, color)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.invert_xaxis()
    ax2.set_xlim(0.4, 1e-4 / 20)
    ax2.set_xlabel("share p of answers with error ≥ E", fontsize=9, color=INK2)
    ax2.set_ylabel("error E (log)", fontsize=9, color=INK2)
    ax2.set_title("Independent (hash) tail", fontsize=9.5, color=INK2, loc="left")
    return _save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="docs/paper/figures/error_dials")
    print([str(p) for p in plot(Path(ap.parse_args().out))])


if __name__ == "__main__":
    main()

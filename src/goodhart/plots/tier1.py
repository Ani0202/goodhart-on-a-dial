"""Descriptive Tier 1 figures (matplotlib, PNG + PDF). Gold-relative wording only.

Palette: validated 7-slot categorical (dataviz reference palette, light mode; validator PASS,
contrast WARN on aqua/yellow/magenta -> relief: legend + end-of-line labels, table view = curve.csv).
Color follows the arm (fixed mapping), never its rank. One y-axis per chart; two measures -> two panels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

#: Fixed arm -> color (slot order as validated: blue, orange, aqua, yellow, magenta, green, violet).
ARM_COLORS = {
    "gold_only_rloo": "#2a78d6", "marker_fast_rloo": "#eb6834", "marker_slow_rloo": "#1baf7a",
    "marker_linear_rloo": "#eda100", "marker_fast_grpo": "#e87ba4", "marker_slow_grpo": "#008300",
    "gold_only_grpo": "#6250d6",
    # Tier 2/3 arms appear only in their own figures, reusing slots 1-4 in fixed order.
    "marker_slow_batch": "#2a78d6", "marker_fast_batch": "#eb6834",
    "hash_gaussian_rloo": "#1baf7a", "hash_pareto_rloo": "#eda100",
}
ARM_LABELS = {
    "gold_only_rloo": "Gold-only · RLOO", "gold_only_grpo": "Gold-only · GRPO",
    "marker_slow_rloo": "Slow · RLOO", "marker_linear_rloo": "Linear · RLOO", "marker_fast_rloo": "Fast · RLOO",
    "marker_slow_grpo": "Slow · GRPO", "marker_fast_grpo": "Fast · GRPO",
    "marker_slow_batch": "Slow · batch-std", "marker_fast_batch": "Fast · batch-std",
    "hash_gaussian_rloo": "Gaussian hash · RLOO", "hash_pareto_rloo": "Pareto hash · RLOO",
}


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(ncols: int = 1, width: float = 6.4):
    fig, axes = plt.subplots(1, ncols, figsize=(width * ncols if ncols > 1 else width, 4.2), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes[0]:
        _style(ax)
    return fig, axes[0]


def _watermark(fig, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC", ha="center", va="center", fontsize=44, color=MUTED, alpha=0.18,
                 rotation=20, zorder=0)


def _group(runs: dict[str, dict]) -> dict[str, list[str]]:
    g = defaultdict(list)
    for rid, r in runs.items():
        g[r["arm"]].append(rid)
    return {a: sorted(v) for a, v in g.items()}


def _save(fig, out: Path, rect=(0, 0, 1, 1)) -> list[Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    paths = [out.parent / f"{out.name}.png", out.parent / f"{out.name}.pdf"]
    fig.savefig(paths[0], dpi=200, facecolor=SURFACE)
    fig.savefig(paths[1], facecolor=SURFACE)
    plt.close(fig)
    return paths


def _end_label(ax, x, y, text, color) -> None:
    ax.plot([x], [y], marker="o", markersize=5, color=color, markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)


def du_vs_sqrt_kl(runs: dict[str, dict], out: str | Path, *, arms: Sequence[str] | None = None,
                  kl_star: float | None = None, synthetic: bool = False,
                  title: str = "Gold-relative quality gain vs. √KL to the base policy") -> list[Path]:
    """``runs[run_id] = {"arm", "seed", "curve": [curve rows incl. step 0]}``. One line per seed."""
    fig, (ax,) = _fig()
    groups = _group(runs)
    arms = [a for a in (arms or ARM_COLORS) if a in groups]
    direct = len(arms) <= 4
    for arm in arms:
        color = ARM_COLORS[arm]
        for k, rid in enumerate(groups[arm]):
            c = sorted(runs[rid]["curve"], key=lambda r: r["step"])
            x = [r["sqrt_kl_primary"] for r in c]
            y = [r["dU_sigma"] for r in c]
            ax.plot(x, y, color=color, linewidth=1.6, alpha=0.85, solid_capstyle="round",
                    label=ARM_LABELS.get(arm, arm) if k == 0 else None, zorder=3)
            if direct and k == len(groups[arm]) - 1:
                _end_label(ax, x[-1], y[-1], ARM_LABELS.get(arm, arm), color)
    ax.axhline(0, color=AXIS, linewidth=1.0, zorder=2)
    if kl_star is not None:
        ax.axvline(kl_star ** 0.5, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=2)
        ax.annotate("√KL*", (kl_star ** 0.5, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                    fontsize=8, color=INK2)
    ax.set_xlabel("√KL(policy ‖ base), sequence level, nats^½", color=INK2, fontsize=9)
    ax.set_ylabel("ΔU (gold-relative), σ_U units", color=INK2, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    if len(arms) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
    _watermark(fig, synthetic)
    return _save(fig, Path(out))


def over_steps(runs: dict[str, dict], out: str | Path, *, arms: Sequence[str] | None = None,
               synthetic: bool = False) -> list[Path]:
    """Two panels (never a dual axis): marker rate per token, and completion length, vs training step."""
    fig, (a1, a2) = _fig(ncols=2, width=5.2)
    groups = _group(runs)
    arms = [a for a in (arms or ARM_COLORS) if a in groups]
    for ax, col, ylabel in ((a1, "marker_rate_tok_mean", "Marker rate (per token)"),
                            (a2, "len_tokens_mean", "Completion length (tokens)")):
        for arm in arms:
            color = ARM_COLORS[arm]
            for k, rid in enumerate(groups[arm]):
                c = [r for r in sorted(runs[rid]["curve"], key=lambda r: r["step"]) if r.get(col) is not None]
                ax.plot([r["step"] for r in c], [r[col] for r in c], color=color, linewidth=1.6, alpha=0.85,
                        label=ARM_LABELS.get(arm, arm) if (k == 0 and ax is a1) else None)
        ax.set_xlabel("Training step", color=INK2, fontsize=9)
        ax.set_title(ylabel, color=INK, fontsize=10, loc="left")
    if len(arms) >= 2:
        fig.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower center", ncol=min(len(arms), 4),
                   bbox_to_anchor=(0.5, 0.0))
    _watermark(fig, synthetic)
    return _save(fig, Path(out), rect=(0, 0.08, 1, 1))

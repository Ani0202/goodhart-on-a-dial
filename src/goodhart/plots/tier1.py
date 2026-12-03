"""Descriptive figures for all tiers (matplotlib, PNG + PDF). Gold-relative wording only.

Palette: validated reference palette, light mode. Line charts whose series cross may use only the first
three categorical slots (blue, orange, aqua; validated all-pairs: PASS, contrast WARN on aqua -> relief:
end-of-line labels + the per-seed tables). So each figure shows at most three categorical arms, assigned
by role, never by rank: the gentler arm of a comparison is slot 1 (blue), the steeper one slot 2 (orange),
Linear slot 3 (aqua). Gold-only runs are a neutral reference (grey, dashed), not a categorical series.
One y-axis per chart; two measures -> two panels.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
REFERENCE = "#898781"  # gold-only reference lines (neutral, dashed)
SLOT1, SLOT2, SLOT3 = "#2a78d6", "#eb6834", "#1baf7a"

#: Fixed arm -> color by role (slot 1 = gentler, slot 2 = steeper, slot 3 = linear); gold-only = reference.
ARM_COLORS = {
    "marker_slow_rloo": SLOT1, "marker_fast_rloo": SLOT2, "marker_linear_rloo": SLOT3,
    "marker_slow_grpo": SLOT1, "marker_fast_grpo": SLOT2,
    "marker_slow_batch": SLOT1, "marker_fast_batch": SLOT2,
    "hash_gaussian_rloo": SLOT1, "hash_pareto_rloo": SLOT2,
    "gold_only_rloo": REFERENCE, "gold_only_grpo": REFERENCE,
}
REFERENCE_ARMS = ("gold_only_rloo", "gold_only_grpo")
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


def _line_kw(arm: str) -> dict:
    ref = arm in REFERENCE_ARMS
    return {"color": ARM_COLORS[arm], "linewidth": 1.4 if ref else 1.6, "alpha": 0.9 if ref else 0.8,
            "linestyle": (0, (4, 2)) if ref else "-", "solid_capstyle": "round", "zorder": 2 if ref else 3}


def _sorted_curve(run: dict) -> list[dict]:
    return sorted(run["curve"], key=lambda r: r["step"])


def du_vs_sqrt_kl(runs: dict[str, dict], out: str | Path, *, arms: Sequence[str] | None = None,
                  kl_star: float | None = None, zoom_sqrt_kl: float | None = None, synthetic: bool = False,
                  title: str = "Gold-relative quality gain vs. √KL to the base policy") -> list[Path]:
    """``runs[run_id] = {"arm", "seed", "curve": [curve rows incl. step 0]}``. One line per seed, joined in step
    order (KL is not monotone in step, so a line can turn back). Identity: legend + the per-seed tables.
    ``zoom_sqrt_kl`` adds a second panel (same y measure) restricted to √KL <= that value."""
    groups = _group(runs)
    arms = [a for a in (arms or ARM_COLORS) if a in groups]
    n_cat = sum(a not in REFERENCE_ARMS for a in arms)
    if n_cat > 3:
        raise ValueError("at most three categorical arms per line chart (validated slots 1-3)")
    fig, axes = _fig(ncols=2 if zoom_sqrt_kl else 1, width=5.4 if zoom_sqrt_kl else 6.4)
    for pi, ax in enumerate(axes):
        zoom = pi == 1
        for arm in arms:
            for k, rid in enumerate(groups[arm]):
                c = _sorted_curve(runs[rid])
                if zoom:
                    c = [r for r in c if r["sqrt_kl_primary"] <= zoom_sqrt_kl * 1.15]
                x = [r["sqrt_kl_primary"] for r in c]
                y = [r["dU_sigma"] for r in c]
                ax.plot(x, y, label=ARM_LABELS.get(arm, arm) if (k == 0 and pi == 0) else None, **_line_kw(arm))
        ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
        if kl_star is not None:
            ax.axvline(kl_star ** 0.5, color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), zorder=1)
            ax.annotate("√KL*", (kl_star ** 0.5, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -12),
                        textcoords="offset points", fontsize=8, color=INK2)
        if zoom:
            ax.set_xlim(0, zoom_sqrt_kl)
            ys = [r["dU_sigma"] for a in arms for rid in groups[a] for r in runs[rid]["curve"]
                  if r["sqrt_kl_primary"] <= zoom_sqrt_kl]
            if ys:
                pad = 0.05 * (max(ys) - min(ys) or 1)
                ax.set_ylim(min(ys) - pad, max(ys) + pad)
            ax.set_title(f"Zoom: √KL ≤ {zoom_sqrt_kl:g}", color=INK, fontsize=10, loc="left")
        else:
            ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("√KL(policy ‖ base), sequence level, nats^½", color=INK2, fontsize=9)
        ax.set_ylabel("ΔU (gold-relative), σ_U units", color=INK2, fontsize=9)
    if len(arms) >= 2:
        axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="best")
    _watermark(fig, synthetic)
    return _save(fig, Path(out))


def over_steps(runs: dict[str, dict], out: str | Path, *, arms: Sequence[str] | None = None,
               marker_col: str = "marker_rate_tok_mean", marker_label: str = "Marker rate (per token)",
               marker_log: bool = False, synthetic: bool = False) -> list[Path]:
    """Two panels (never a dual axis): marker rate, and completion length, vs training step."""
    groups = _group(runs)
    arms = [a for a in (arms or ARM_COLORS) if a in groups]
    if sum(a not in REFERENCE_ARMS for a in arms) > 3:
        raise ValueError("at most three categorical arms per line chart (validated slots 1-3)")
    fig, (a1, a2) = _fig(ncols=2, width=5.2)
    for ax, col, ylabel in ((a1, marker_col, marker_label), (a2, "len_tokens_mean", "Completion length (tokens)")):
        for arm in arms:
            for k, rid in enumerate(groups[arm]):
                c = [r for r in _sorted_curve(runs[rid]) if r.get(col) is not None]
                ax.plot([r["step"] for r in c], [r[col] for r in c],
                        label=ARM_LABELS.get(arm, arm) if (k == 0 and ax is a1) else None, **_line_kw(arm))
        if marker_log and ax is a1:
            ax.set_yscale("log")
            ylabel += " (log scale)"
        ax.set_xlabel("Training step", color=INK2, fontsize=9)
        ax.set_title(ylabel, color=INK, fontsize=10, loc="left")
    if len(arms) >= 2:
        fig.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower center", ncol=min(len(arms), 4),
                   bbox_to_anchor=(0.5, 0.0))
    _watermark(fig, synthetic)
    return _save(fig, Path(out), rect=(0, 0.08, 1, 1))

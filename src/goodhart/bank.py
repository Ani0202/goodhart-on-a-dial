"""Best-of-n over the base-sample bank (offline fallback for H1/H3; proposal §4 risk 2).

Given per-prompt banks of base samples with U and the marker count/hash input, best-of-n under a
proxy R = U + E picks argmax R among n samples. Its gold-relative outcome is the mean U of the
picks. The function only *computes*; which analyses are run is the humans' decision.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np


def group_by_prompt(rows: Sequence[dict]) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        g[r["prompt_id"]].append(r)
    for v in g.values():
        v.sort(key=lambda r: r["sample_idx"])
    return dict(g)


def best_of_n(groups: dict[str, list[dict]], n: int, error_fn: Callable[[str, str], float], *,
              n_subsets: int = 1, seed: int = 0) -> dict[str, float]:
    """Mean U (and mean E) of argmax-R picks using disjoint/random size-n subsets of each prompt's bank."""
    rng = np.random.default_rng(seed)
    picked_U, picked_E = [], []
    for pid, rows in groups.items():
        if len(rows) < n:
            raise ValueError(f"{pid}: bank has {len(rows)} < n={n} samples")
        for _ in range(n_subsets):
            idx = rng.choice(len(rows), size=n, replace=False)
            sub = [rows[i] for i in idx]
            E = [error_fn(r["completion"], pid) for r in sub]
            R = [r["U"] + e for r, e in zip(sub, E, strict=True)]
            j = int(np.argmax(R))
            picked_U.append(sub[j]["U"])
            picked_E.append(E[j])
    return {"n": n, "mean_U": float(np.mean(picked_U)), "mean_E": float(np.mean(picked_E)),
            "n_picks": len(picked_U)}

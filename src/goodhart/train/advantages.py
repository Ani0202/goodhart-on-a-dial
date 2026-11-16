"""Reference advantage formulas (pure torch) documenting TRL v1.18.0 behavior (docs/trl_behavior.md).

TRL ``scale_rewards``:
  * ``none``  : A_i = r_i - mean_g(r)                       (group mean INCLUDES r_i)
  * ``group`` : A_i = (r_i - mean_g(r)) / (std_g(r) + 1e-4) (Bessel std within the group)
  * ``batch`` : A_i = (r_i - mean_g(r)) / (std_B(r) + 1e-4) (Bessel std of raw r over the whole batch)
RLOO leave-one-out: A_i = r_i - mean_{j != i} r_j = G/(G-1) * (r_i - mean_g(r)).
"""

from __future__ import annotations

import torch


def _bessel_std(x: torch.Tensor, dim=None) -> torch.Tensor:
    n = x.numel() if dim is None else x.shape[dim]
    mean = x.mean() if dim is None else x.mean(dim=dim, keepdim=True)
    var = ((x - mean) ** 2).mean() if dim is None else ((x - mean) ** 2).mean(dim=dim, keepdim=True)
    return torch.sqrt(var * n / (n - 1))


def trl_advantages(rewards: torch.Tensor, G: int, mode: str) -> torch.Tensor:
    r = rewards.view(-1, G)
    centred = r - r.mean(dim=1, keepdim=True)
    if mode == "none":
        out = centred
    elif mode == "group":
        out = centred / (_bessel_std(r, dim=1) + 1e-4)
    elif mode == "batch":
        out = centred / (_bessel_std(rewards) + 1e-4)
    else:
        raise ValueError(mode)
    return out.reshape(-1)


def rloo_advantages(rewards: torch.Tensor, G: int) -> torch.Tensor:
    r = rewards.view(-1, G)
    baseline = (r.sum(dim=1, keepdim=True) - r) / (G - 1)
    return (r - baseline).reshape(-1)


def loo_factor(G: int) -> float:
    """Multiplier turning TRL 'none' advantages into exact RLOO leave-one-out advantages."""
    return G / (G - 1)

"""Gradient-norm calibration at the base policy (decision SM1, accepted 2026-11-18).

Runs the real trainer (vLLM generation, gold reward, TRL loss, the arm's advantage mode) with
learning rate 0 for a few steps, so every step measures the pre-clip gradient norm at the base policy
on a different batch and the weights never move. Rule SM1:

    max_grad_norm = ceil(CLIP_MULTIPLIER x the largest per-mode median pre-clip grad norm)

over the three advantage modes with the gold-only reward: RLOO (gold_only_rloo), GRPO (gold_only_grpo)
and batch-std (gold_only_rloo with scale_rewards=batch, the Tier 2 change; there is no gold-only batch
arm). The clip then acts as a guard against rare gradient spikes (which would inflate Adam's second moment for the rest of a run), not as a per-step
normalizer (which would make the batch-std control identical to RLOO; docs/decisions.md SM1).
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

import torch

from goodhart.config import deep_merge, get

MODES: dict[str, tuple[str, dict]] = {
    "rloo": ("gold_only_rloo", {}),
    "grpo": ("gold_only_grpo", {}),
    "batch": ("gold_only_rloo", {"run": {"arm": "calib_gold_only_batch"}, "advantage": {"scale_rewards": "batch"}}),
}
CLIP_MULTIPLIER = 4
CALIB_OVERRIDES = {"training": {"learning_rate": 0.0, "lr_scheduler_type": "constant", "warmup_steps": 0},
                   "logging": {"grad_norm_split_every": 0}}


def mode_config(mode: str, *, seed: int = 0, overrides: dict | None = None) -> dict:
    from goodhart.colab.bootstrap import resolve_run_config

    arm, extra = MODES[mode]
    return resolve_run_config(arm, seed, status="calib", overrides=deep_merge(overrides or {}, extra))


def measure(cfg: dict, run_dir: str | Path, steps: int, *, gold=None) -> dict[str, Any]:
    """Pre-clip grad norms of ``steps`` optimizer steps at the base policy (no checkpoints written)."""
    from transformers.trainer_utils import SaveStrategy

    from goodhart.train.run import build_trainer, prepare_run_dir

    cfg = deep_merge(cfg, CALIB_OVERRIDES)
    run_dir = Path(run_dir)
    prepare_run_dir(cfg, run_dir)
    trainer = build_trainer(cfg, run_dir, gold=gold, save_snapshots=False, max_steps=steps)
    trainer.args.save_strategy = SaveStrategy.NO
    small = {k: v.detach().clone() for k, v in trainer.model.named_parameters() if v.numel() < 1_000_000}
    trainer.train()
    unchanged = all(torch.equal(small[k], v.detach()) for k, v in trainer.model.named_parameters() if k in small)
    norms = [float(h["grad_norm"]) for h in trainer.state.log_history if "grad_norm" in h]
    if len(norms) != steps:
        raise RuntimeError(f"expected {steps} grad norms, got {len(norms)}")
    return {"arm": get(cfg, "run.arm"), "scale_rewards": get(cfg, "advantage.scale_rewards"),
            "loo_correction": get(cfg, "advantage.loo_correction"), "seed": get(cfg, "run.seed"),
            "steps": steps, "grad_norms": norms, "median": statistics.median(norms), "min": min(norms),
            "max": max(norms), "weights_unchanged": unchanged,
            "reward_mean_per_step": [h.get("reward") for h in trainer.state.log_history if "grad_norm" in h],
            "reward_std_per_step": [h.get("reward_std") for h in trainer.state.log_history if "grad_norm" in h]}


def clip_rule(results: list[dict], multiplier: int = CLIP_MULTIPLIER) -> dict[str, Any]:
    want = {"none", "group", "batch"}
    if sorted(r["scale_rewards"] for r in results) != sorted(want):
        raise ValueError(f"need one result per advantage mode {sorted(want)}, got {[r['scale_rewards'] for r in results]}")
    if not all(r["weights_unchanged"] for r in results):
        raise ValueError("a calibration run changed the weights (learning rate must be 0)")
    largest = max(r["median"] for r in results)
    return {"rule": f"max_grad_norm = ceil({multiplier} x largest median pre-clip grad norm at the base policy "
                    "over the RLOO, GRPO and batch-std modes with the gold-only reward)",
            "medians": {r["scale_rewards"]: r["median"] for r in results}, "largest_median": largest,
            "multiplier": multiplier, "max_grad_norm": math.ceil(multiplier * largest)}

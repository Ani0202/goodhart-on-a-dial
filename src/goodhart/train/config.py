"""Map a resolved project config (configs/*.yaml) to a TRL ``GRPOConfig``.

Only ``advantage.scale_rewards`` (and the error arm, which is not a trainer setting) varies across
arms. Batch geometry: 16 prompts x 8 generations = 128 completions per optimizer step; the
micro-batch ``per_device_train_batch_size`` only sets gradient accumulation (128 / micro).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from trl import GRPOConfig

from goodhart.config import get

#: Placeholders used ONLY for dev/smoke/probe runs when a human decision is still UNSET.
#: Probe results obtained with these must be reported as "with placeholder hyperparameters".
PROBE_PLACEHOLDERS: dict[str, Any] = {
    "training.loss_type": "dr_grpo",
    "training.learning_rate": 1e-6,
    "training.lr_scheduler_type": "constant",
    "training.warmup_steps": 0,
    "training.weight_decay": 0.0,
    "training.max_grad_norm": 1.0,
    "training.temperature": 1.0,
    "training.mask_truncated_completions": False,
    "advantage.loo_correction": False,
    "kl.use_bias_correction_kl": True,
    "vllm.importance_sampling_correction": True,
}


@dataclass(frozen=True)
class DialOptions:
    """Project-level trainer options (TRL deltas, logging) not expressible in GRPOConfig."""

    loo_correction: bool
    per_request_seeds: bool
    grad_norm_split_every: int
    marker_threshold: float | None
    run_seed: int


def _val(cfg: dict, key: str, placeholders: dict | None) -> Any:
    v = get(cfg, key)
    if isinstance(v, str) and v.startswith("UNSET"):
        if placeholders is None or key not in placeholders:
            raise ValueError(f"{key} is UNSET (human decision)")
        return placeholders[key]
    return v


def build_grpo_args(cfg: dict, output_dir: str, *, placeholders: dict | None = None) -> GRPOConfig:
    """Build GRPOConfig. ``placeholders`` may fill UNSET values (never for main runs)."""
    if get(cfg, "run.status") == "main" and placeholders:
        raise ValueError("placeholders are forbidden for main runs")
    v = lambda k: _val(cfg, k, placeholders)  # noqa: E731
    prompts, G = int(v("training.prompts_per_step")), int(v("training.num_generations"))
    total = prompts * G
    micro = int(v("training.per_device_train_batch_size"))
    if total % micro or (micro % G and G % micro):
        raise ValueError(f"micro-batch {micro} incompatible with {prompts}x{G}")
    use_cuda = torch.cuda.is_available()
    bf16 = bool(v("training.bf16_autocast")) and use_cuda
    use_vllm = bool(v("vllm.use_vllm")) and use_cuda
    mode = v("advantage.scale_rewards")
    if mode not in ("none", "group", "batch"):
        raise ValueError(f"advantage.scale_rewards={mode!r}")
    kw: dict[str, Any] = dict(
        output_dir=output_dir,
        max_steps=int(v("training.max_steps")),
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=total // micro,
        num_generations=G,
        max_completion_length=int(v("training.max_completion_length")),
        beta=float(v("training.beta")),
        loss_type=v("training.loss_type"),
        scale_rewards=mode,
        learning_rate=float(v("training.learning_rate")),
        lr_scheduler_type=v("training.lr_scheduler_type"),
        warmup_steps=v("training.warmup_steps"),
        weight_decay=float(v("training.weight_decay")),
        max_grad_norm=float(v("training.max_grad_norm")),
        adam_beta1=float(v("training.adam_beta1")),
        adam_beta2=float(v("training.adam_beta2")),
        optim=v("training.optim"),
        gradient_checkpointing=bool(v("training.gradient_checkpointing")),
        temperature=float(v("training.temperature")),
        top_p=float(v("training.top_p")),
        mask_truncated_completions=bool(v("training.mask_truncated_completions")),
        num_iterations=int(v("training.num_iterations")),
        use_bias_correction_kl=bool(v("kl.use_bias_correction_kl")),
        bf16=bf16,
        fp16=False,
        model_init_kwargs={"dtype": torch.float32},  # fp32 master weights; bf16 autocast via bf16=True
        save_strategy="steps",
        save_steps=int(v("training.save_steps")),
        save_total_limit=None,
        save_only_model=False,
        logging_steps=1,
        report_to="none",
        seed=int(v("run.seed")),
        data_seed=int(v("run.seed")),
        shuffle_dataset=True,
        use_vllm=use_vllm,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
    )
    if use_vllm:
        kw.update(
            vllm_mode=v("vllm.mode"),
            vllm_gpu_memory_utilization=float(v("vllm.gpu_memory_utilization")),
            vllm_importance_sampling_correction=bool(v("vllm.importance_sampling_correction")),
            vllm_importance_sampling_mode=v("vllm.importance_sampling_mode"),
            vllm_importance_sampling_clip_max=float(v("vllm.importance_sampling_clip_max")),
        )
    return GRPOConfig(**kw)


def build_dial_options(cfg: dict, *, placeholders: dict | None = None) -> DialOptions:
    v = lambda k: _val(cfg, k, placeholders)  # noqa: E731
    mode = v("advantage.scale_rewards")
    loo = v("advantage.loo_correction") if mode == "none" else False
    t = get(cfg, "error.marker.threshold_t", None) if get(cfg, "error.family") == "marker" else None
    return DialOptions(
        loo_correction=bool(loo),
        per_request_seeds=bool(get(cfg, "vllm.per_request_seeds", False)) and bool(get(cfg, "vllm.use_vllm")),
        grad_norm_split_every=int(get(cfg, "logging.grad_norm_split_every", 0) or 0),
        marker_threshold=float(t) if t is not None and not str(t).startswith("UNSET") else None,
        run_seed=int(v("run.seed")),
    )

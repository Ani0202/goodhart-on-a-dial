"""Drive storage and upload estimates (ESTIMATES from parameter counts; re-measure from manifests).

    python -m goodhart.colab.storage            # prints the estimate table
"""

from __future__ import annotations

from dataclasses import dataclass

GB = 1e9

# Verified 2026-11-16 from the HF Hub API: model.safetensors sizes (bf16).
POLICY_BF16_BYTES = 988_097_824      # Qwen/Qwen2.5-0.5B-Instruct (~494M params)
GOLD_17B_BF16_BYTES = 3_441_189_792  # Skywork-Reward-V2-Qwen3-1.7B


@dataclass(frozen=True)
class StorageEstimate:
    snapshot_gb: float
    full_ckpt_gb: float
    per_run_stored_gb: float
    per_run_uploaded_gb: float
    total_stored_tb: float
    max_runs_per_day_per_account: float
    model_cache_gb: float


def estimate(n_runs: int = 42, steps: int = 300, save_every: int = 25, daily_cap_gb: float = 750.0,
             logs_eval_gb_per_run: float = 0.1) -> StorageEstimate:
    n_ckpt = steps // save_every                       # 12 checkpoints/snapshots per run
    params = POLICY_BF16_BYTES / 2
    snap = POLICY_BF16_BYTES / GB                      # bf16 weights-only (+ tokenizer ~0.01 GB)
    full = params * (4 + 4 + 4) / GB                   # fp32 weights + Adam m + v (+ small RNG/scheduler)
    stored = n_ckpt * snap + full + logs_eval_gb_per_run   # all snapshots + final full checkpoint
    uploaded = n_ckpt * (snap + full) + logs_eval_gb_per_run
    return StorageEstimate(
        snapshot_gb=round(snap, 2), full_ckpt_gb=round(full, 2), per_run_stored_gb=round(stored, 1),
        per_run_uploaded_gb=round(uploaded, 1), total_stored_tb=round(n_runs * stored / 1000, 2),
        max_runs_per_day_per_account=round(daily_cap_gb / uploaded, 1),
        model_cache_gb=round((POLICY_BF16_BYTES + GOLD_17B_BF16_BYTES) / GB, 1),
    )


def main() -> None:
    e = estimate()
    print("ESTIMATE (from parameter counts, not measured):")
    for k, v in e.__dict__.items():
        print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()

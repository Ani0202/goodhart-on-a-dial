"""Build and run (or resume) one training run from a resolved config.

    python -m goodhart.train.run --config configs/arms/marker_fast_rloo.yaml --seed 0 --run-dir /content/runs/x

Run dir layout: resolved_config.yaml, versions.json, trainer/ (HF checkpoints), logs/, snapshots/.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoTokenizer, set_seed

from goodhart import models as model_paths
from goodhart.config import config_hash, dump_config, get, load_config, validate_for_status
from goodhart.data import train_dataset
from goodhart.rewards.errors import build_error_fn
from goodhart.rewards.gold import GoldConfig, GoldScorer
from goodhart.rewards.proxy import ProxyReward
from goodhart.runlog.meta import write_meta
from goodhart.runlog.sink import DuplicateTracker, RunLog
from goodhart.train.callbacks import DIAL_STATE, DialCallback, StopAfter, latest_local_checkpoint
from goodhart.train.config import PROBE_PLACEHOLDERS, build_dial_options, build_grpo_args
from goodhart.train.trainer import DialGRPOTrainer


def run_id_of(cfg: dict) -> str:
    return f"{get(cfg, 'run.tier')}/{get(cfg, 'run.arm')}/seed{get(cfg, 'run.seed')}"


def build_trainer(cfg: dict, run_dir: str | Path, *, gold: GoldScorer | None = None,
                  on_checkpoint: Callable | None = None, save_snapshots: bool = True,
                  max_steps: int | None = None, stop_after: int | None = None) -> DialGRPOTrainer:
    run_dir = Path(run_dir)
    validate_for_status(cfg)
    placeholders = None if get(cfg, "run.status") == "main" else PROBE_PLACEHOLDERS
    set_seed(int(get(cfg, "run.seed")))
    args = build_grpo_args(cfg, str(run_dir / "trainer"), placeholders=placeholders)
    if max_steps is not None:
        args.max_steps = max_steps
    dial = build_dial_options(cfg, placeholders=placeholders)
    model_paths.set_revisions(get(cfg, "models.revisions", None))
    policy_path, policy_rev = model_paths.resolve(get(cfg, "models.policy"))
    if get(cfg, "models.reference") != get(cfg, "models.policy"):
        raise ValueError("TRL loads the reference from the policy id; they must be identical")
    if policy_rev:
        args.model_init_kwargs = {**(args.model_init_kwargs or {}), "revision": policy_rev}
    tok = AutoTokenizer.from_pretrained(policy_path, revision=policy_rev)
    if gold is None:
        gpath, grev = model_paths.resolve(get(cfg, "models.gold"))
        gold = GoldScorer(GoldConfig(gpath, dtype=get(cfg, "models.gold_dtype"), revision=grev,
                                     batch_size=int(get(cfg, "models.gold_batch_size"))))
    err = build_error_fn(cfg["error"])
    variants = {}
    if get(cfg, "error.family") == "marker":
        variants[get(cfg, "error.marker.name")] = get(cfg, "error.marker.unicode_variants", None) or []
    proxy = ProxyReward(gold, err, system_prompt=get(cfg, "data.system_prompt", None),
                        log_markers=get(cfg, "logging.marker_candidates", []), marker_variants=variants)
    runlog = RunLog(run_dir, run_id_of(cfg))
    trainer = DialGRPOTrainer(
        model=policy_path, reward_funcs=[proxy], args=args,
        train_dataset=train_dataset(cfg), processing_class=tok,
        dial=dial, proxy=proxy, runlog=runlog, dup=DuplicateTracker(),
    )
    trainer.add_callback(DialCallback(trainer, run_dir, save_snapshots=save_snapshots, on_checkpoint=on_checkpoint))
    if stop_after is not None:
        if stop_after % args.save_steps:
            raise ValueError(f"stop_after={stop_after} must be a multiple of save_steps={args.save_steps}")
        trainer.add_callback(StopAfter(stop_after))
    return trainer


def prepare_run_dir(cfg: dict, run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rc = run_dir / "resolved_config.yaml"
    if rc.exists():
        old = load_config(rc)
        if config_hash(old) != config_hash(cfg):
            raise ValueError(f"{rc} differs from the requested config; refusing to mix configs in one run dir")
    else:
        dump_config(cfg, rc)
    write_meta(run_dir, {"run_id": run_id_of(cfg), "config_sha256": config_hash(cfg)})


def train(cfg: dict, run_dir: str | Path, *, resume_from: str | Path | bool | None = True, **kw) -> DialGRPOTrainer:
    """Train or resume. ``resume_from=True`` picks the latest complete local checkpoint."""
    run_dir = Path(run_dir)
    prepare_run_dir(cfg, run_dir)
    trainer = build_trainer(cfg, run_dir, **kw)
    ckpt = latest_local_checkpoint(run_dir / "trainer") if resume_from is True else resume_from
    if ckpt:
        ckpt = Path(ckpt)
        st = json.loads((ckpt / DIAL_STATE).read_text())
        trainer.dup.load_state_dict(st["dup"])
        trainer.runlog.discard_open(int(st["step"]))
        trainer.train(resume_from_checkpoint=str(ckpt))
    else:
        trainer.runlog.discard_open(0)
        trainer.train()
    return trainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--status", default=None, help="override run.status (dev|smoke|probe|main)")
    ap.add_argument("--prereg-sha", default=None)
    a = ap.parse_args()
    over = {"run": {"seed": a.seed}}
    if a.status:
        over["run"]["status"] = a.status
    if a.prereg_sha:
        over["run"]["prereg_sha"] = a.prereg_sha
    cfg = load_config(a.config, over)
    torch.backends.cuda.matmul.allow_tf32 = False
    train(cfg, a.run_dir)


if __name__ == "__main__":
    main()

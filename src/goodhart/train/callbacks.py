"""Trainer callback: step logs, checkpoint-aligned log chunks, duplicate state, bf16 eval snapshots.

Order per optimizer step s (HF Trainer): on_log(s) -> [save checkpoint-s] -> on_save(s).
on_save writes ``dial_state.json`` into checkpoint-s, seals log chunk s, saves the bf16
weights-only snapshot ``snapshots/step_<s>``, then calls ``on_checkpoint(step, ckpt_dir)``
(the Drive sync hook from goodhart.colab.ckpt_sync). A checkpoint is complete only after all of these.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from transformers import TrainerCallback

DIAL_STATE = "dial_state.json"


def save_bf16_snapshot(model, tokenizer, dest: Path) -> Path:
    """Weights-only bf16 snapshot via write-to-temp-then-rename (never a partial dir)."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    model.save_pretrained(tmp, state_dict=sd, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(tmp)
    cfg = json.loads((tmp / "config.json").read_text())
    cfg["torch_dtype"] = "bfloat16"
    cfg["dtype"] = "bfloat16"
    (tmp / "config.json").write_text(json.dumps(cfg, indent=2))
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(tmp, dest)
    return dest


class DialCallback(TrainerCallback):
    def __init__(self, trainer, run_dir: str | Path, *, save_snapshots: bool = True,
                 on_checkpoint: Callable[[int, Path], None] | None = None) -> None:
        self.trainer = trainer
        self.run_dir = Path(run_dir)
        self.save_snapshots = save_snapshots
        self.on_checkpoint = on_checkpoint

    def on_log(self, args, state, control, logs: dict[str, Any] | None = None, **kwargs):
        if not logs or "loss" not in logs or self.trainer.runlog is None:
            return
        step = state.global_step
        row = {"step": step, "trl": dict(logs)}
        row.update(self.trainer.dial_step_agg.pop(step, {}))
        row.update(self.trainer.dial_grad_norms.pop(step, {}))
        self.trainer.runlog.append_step(row)

    def on_save(self, args, state, control, **kwargs):
        step = state.global_step
        ckpt = Path(args.output_dir) / f"checkpoint-{step}"
        (ckpt / DIAL_STATE).write_text(json.dumps({"step": step, "dup": self.trainer.dup.state_dict()}))
        if self.trainer.runlog is not None:
            self.trainer.runlog.finalize_chunk(step)
        if self.save_snapshots:
            save_bf16_snapshot(self.trainer.model, self.trainer.processing_class,
                               self.run_dir / "snapshots" / f"step_{step:05d}")
        if self.on_checkpoint is not None:
            self.on_checkpoint(step, ckpt)


def latest_local_checkpoint(output_dir: str | Path) -> Path | None:
    """Latest checkpoint-N dir that has trainer_state.json and dial_state.json (i.e. on_save finished)."""
    cands = []
    for p in Path(output_dir).glob("checkpoint-*"):
        if (p / "trainer_state.json").exists() and (p / DIAL_STATE).exists():
            try:
                cands.append((int(p.name.split("-")[1]), p))
            except ValueError:
                continue
    return max(cands)[1] if cands else None

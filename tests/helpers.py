"""Shared helpers for CPU trainer tests (tiny models, SYNTHETIC prompts)."""

from __future__ import annotations

from pathlib import Path

from goodhart.config import deep_merge, load_config

ROOT = Path(__file__).resolve().parents[1]


def smoke_cfg(**over) -> dict:
    cfg = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    return deep_merge(cfg, over) if over else cfg

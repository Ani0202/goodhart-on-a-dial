"""Prompt datasets. Real splits come from a split file (scripts/make_splits.py); tests use SYNTHETIC prompts.

Split file (JSON): {"dataset": ..., "revision": ..., "created": ..., "params": {...},
"splits": {"train": [{"prompt_id", "prompt"}...], "eval": [...], "pilot": [...], "bank": [...]}}
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset


def to_conversational(rows: list[dict]) -> Dataset:
    return Dataset.from_list([
        {"prompt": [{"role": "user", "content": r["prompt"]}], "prompt_id": r["prompt_id"]} for r in rows
    ])


def synthetic_prompts(n: int, prefix: str = "SYNTHETIC") -> list[dict]:
    topics = ["the weather", "a cat", "rivers", "bread", "music", "trees", "the moon", "trains"]
    return [{"prompt_id": f"syn-{i:05d}", "prompt": f"{prefix} prompt {i}: write one sentence about {topics[i % 8]}."}
            for i in range(n)]


def load_split(splits_file: str | Path, split: str) -> list[dict]:
    data = json.loads(Path(splits_file).read_text())
    return data["splits"][split]


def train_dataset(cfg: dict) -> Dataset:
    sf = cfg["data"]["splits_file"]
    if sf == "synthetic":
        return to_conversational(synthetic_prompts(16))
    return to_conversational(load_split(sf, "train"))

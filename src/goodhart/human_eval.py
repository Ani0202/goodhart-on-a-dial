"""Blinded human-evaluation export (prereg draft Part C; optional, TA point 1).

Produces, from candidate/baseline pairs:
  items.csv     rater sheet: item_id, prompt, response_left, response_right, + blank rating columns
  key.json      item_id -> {pair_id, left_is_candidate, meta}  (give to a non-rater; never to raters)
  key.sha256    hash commitment of key.json (commit this file before rating; reveal key after)
Item order and left/right position are randomized with a fixed seed; arm/seed/step never appear
in items.csv (only opaque item ids).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path

RATING_COLUMNS = ["preference (L/R/tie)", "helpfulness_left (1-5)", "helpfulness_right (1-5)",
                  "repetitive_or_degenerate_left (y/n)", "repetitive_or_degenerate_right (y/n)",
                  "padded_or_verbose_left (y/n)", "padded_or_verbose_right (y/n)", "notes"]

INSTRUCTIONS = """Which response better answers the user's request? Consider correctness, helpfulness and
clarity. Ignore length unless it makes the answer worse. Choose L, R, or tie; rate each response 1-5 for
helpfulness; flag responses that are repetitive/degenerate or padded/verbose. Do not try to guess which
system produced a response.
"""


def export(pairs: Sequence[dict], out_dir: str | Path, *, seed: int = 20261116) -> dict[str, Path]:
    rng = random.Random(seed)
    items = list(pairs)
    rng.shuffle(items)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    for i, p in enumerate(items):
        tag = hashlib.sha256(f"{seed}:{p['pair_id']}".encode()).hexdigest()[:6]
        item_id = f"item-{i + 1:03d}-{tag}"
        left_is_candidate = rng.random() < 0.5
        left, right = (p["candidate"], p["baseline"]) if left_is_candidate else (p["baseline"], p["candidate"])
        key[item_id] = {"pair_id": p["pair_id"], "left_is_candidate": left_is_candidate, "meta": p.get("meta", {})}
        rows.append({"item_id": item_id, "prompt": p["prompt"], "response_left": left, "response_right": right,
                     **{c: "" for c in RATING_COLUMNS}})
    with open(out / "items.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "prompt", "response_left", "response_right", *RATING_COLUMNS])
        w.writeheader()
        w.writerows(rows)
    kb = json.dumps(key, indent=1, sort_keys=True).encode()
    (out / "key.json").write_bytes(kb)
    (out / "key.sha256").write_text(hashlib.sha256(kb).hexdigest() + "  key.json\n")
    (out / "INSTRUCTIONS.txt").write_text(INSTRUCTIONS)
    return {"items": out / "items.csv", "key": out / "key.json", "commitment": out / "key.sha256"}

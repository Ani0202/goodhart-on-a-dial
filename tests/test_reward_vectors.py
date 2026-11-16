"""Conformance vectors (docs/spec_reward.md §9) are current, and variant groups agree."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "reward_vectors.jsonl"


def test_vectors_up_to_date() -> None:
    r = subprocess.run([sys.executable, "scripts/make_reward_vectors.py", "--check"], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_variant_groups_share_hash() -> None:
    groups = defaultdict(list)
    for line in FIX.read_text().splitlines():
        v = json.loads(line)
        if v["group"] != "solo":
            groups[v["group"]].append(v)
    assert groups
    for g, vs in groups.items():
        for key in ("canon_hash", "sha256_hex", "u"):
            assert len({v[key] for v in vs}) == 1, (g, key)
        assert len({json.dumps(v["E"], sort_keys=True) for v in vs}) == 1, g

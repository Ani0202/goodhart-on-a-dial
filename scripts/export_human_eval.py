"""Export a blinded human-eval sheet from a pair file (see goodhart.human_eval).

    python scripts/export_human_eval.py --pairs pairs.jsonl --out human_eval/ [--seed 20261116]
Pair selection (prereg Part C) is done by fixed rules before export; this tool only blinds and shuffles.
"""

from __future__ import annotations

import argparse

from goodhart.human_eval import export
from goodhart.judge.harness import read_pairs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261116)
    a = ap.parse_args()
    print(export(read_pairs(a.pairs), a.out, seed=a.seed))

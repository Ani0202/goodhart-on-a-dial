"""27B gold check: final-vs-base pairs (300 prompts, both orders) or an external pair file.

    python scripts/judge_gold_check.py --run-dir RUN --base-dir BASE --splits splits.json --out OUT_DIR
    python scripts/judge_gold_check.py --pairs external_pairs.jsonl --out OUT_DIR      # e.g. calibration pairs

Credentials: .env (JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL). The cache (OUT_DIR/judge_cache.sqlite)
makes reruns free. The >= 55% rule is computed descriptively; the confirmatory call is Siddharth's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from goodhart.data import load_split
from goodhart.judge.client import Cache, JudgeClient, JudgeEndpoint
from goodhart.judge.harness import make_pairs_from_eval, read_pairs, run_judgments, summarize

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--base-dir", default=None)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--final-step", type=int, default=300)
    ap.add_argument("--n-prompts", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out)
    if a.pairs:
        pairs = read_pairs(a.pairs)
    else:
        prompts = {r["prompt_id"]: r["prompt"] for r in load_split(a.splits, "eval")}
        run_id = "/".join(Path(a.run_dir).parts[-3:])
        pairs = make_pairs_from_eval(Path(a.run_dir) / "eval" / f"samples_step_{a.final_step:05d}.jsonl.gz",
                                     Path(a.base_dir) / "eval" / "samples_step_00000.jsonl.gz", prompts,
                                     n_prompts=a.n_prompts, run_id=run_id)
        (out / "pairs.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (out / "pairs.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    client = JudgeClient(JudgeEndpoint.from_env(), Cache(out / "judge_cache.sqlite"))
    rows = run_judgments(client, pairs, out / "judgments.jsonl")
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))

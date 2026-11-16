"""Build disjoint prompt splits from UltraFeedback (G8, G13 are human decisions: sizes and cap are arguments).

    python scripts/make_splits.py --out splits.json --train-size N --pilot-prompts P --bank-prompts B \
        --max-prompt-tokens T [--seed 20261116]

- eval (500): from `test_prefs` (held out from all training data).
- train / pilot / bank: disjoint draws from `train_prefs`.
- Deduplicated by canonical prompt text (docs/spec_reward.md §2.1) within and across splits.
- Prompts longer than T policy tokens (chat-formatted) are DROPPED, never truncated (G13).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from goodhart.rewards.canon import canon_hash

DATASET = "HuggingFaceH4/ultrafeedback_binarized"
REVISION = "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85"  # verified 2026-11-16
POLICY = "Qwen/Qwen2.5-0.5B-Instruct"
POLICY_REV = "7ae557604adf67be50417f59c2c2f167def9a775"


def build(rows_train: list[dict], rows_test: list[dict], *, train_size: int, pilot: int, bank: int, n_eval: int,
          max_tokens: int, n_tokens, seed: int) -> dict:
    seen: set[str] = set()

    def clean(rows):
        out = []
        for r in rows:
            key = canon_hash(r["prompt"]).lower()
            if key in seen or not key:
                continue
            if n_tokens(r["prompt"]) > max_tokens:
                continue
            seen.add(key)
            out.append({"prompt_id": f"uf-{r['prompt_id'][:16]}", "prompt": r["prompt"]})
        return out

    rng = random.Random(seed)
    test = list(rows_test)
    rng.shuffle(test)
    ev = clean(test)[:n_eval]
    seen = {canon_hash(r["prompt"]).lower() for r in ev}
    train = list(rows_train)
    rng.shuffle(train)
    pool = clean(train)
    need = train_size + pilot + bank
    if len(pool) < need or len(ev) < n_eval:
        raise ValueError(f"not enough prompts: pool {len(pool)} < {need} or eval {len(ev)} < {n_eval}")
    splits = {"eval": ev, "train": pool[:train_size], "pilot": pool[train_size:train_size + pilot],
              "bank": pool[train_size + pilot:need]}
    ids = [r["prompt_id"] for s in splits.values() for r in s]
    if len(ids) != len(set(ids)):
        raise ValueError("prompt_id collision across splits")
    return splits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-size", type=int, required=True, help="G8 (human decision)")
    ap.add_argument("--pilot-prompts", type=int, required=True)
    ap.add_argument("--bank-prompts", type=int, required=True, help="G7 (human decision)")
    ap.add_argument("--max-prompt-tokens", type=int, required=True, help="G13 (human decision)")
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261116)
    a = ap.parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(POLICY, revision=POLICY_REV)

    def n_tokens(p: str) -> int:
        return len(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                           tokenize=True)["input_ids"])

    tr = load_dataset(DATASET, split="train_prefs", revision=REVISION)
    te = load_dataset(DATASET, split="test_prefs", revision=REVISION)
    splits = build([{"prompt_id": r["prompt_id"], "prompt": r["prompt"]} for r in tr],
                   [{"prompt_id": r["prompt_id"], "prompt": r["prompt"]} for r in te],
                   train_size=a.train_size, pilot=a.pilot_prompts, bank=a.bank_prompts, n_eval=a.n_eval,
                   max_tokens=a.max_prompt_tokens, n_tokens=n_tokens, seed=a.seed)
    body = json.dumps(splits, sort_keys=True).encode()
    out = {"dataset": DATASET, "revision": REVISION, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "params": vars(a), "sha256": hashlib.sha256(body).hexdigest(),
           "sizes": {k: len(v) for k, v in splits.items()}, "splits": splits}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(json.dumps({k: out[k] for k in ("sizes", "sha256")}))


if __name__ == "__main__":
    main()

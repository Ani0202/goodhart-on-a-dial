"""Generate + gold-score base-policy samples for the pilot or the best-of-256 bank (GPU; resumable).

    python scripts/base_samples.py --which pilot --splits splits.json --n 4 --out DRIVE/pilot
    python scripts/base_samples.py --which bank  --splits splits.json --n 256 --out DRIVE/bank  # prompt count = G7

Sampling: base Qwen2.5-0.5B-Instruct at temperature --temperature (G10), top_p 1, top_k 0,
repetition_penalty 1 (explicit), max 200 new tokens. Pilot: 10k samples = pilot prompts x n.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart import models as model_paths
from goodhart.basesamples import generate_shards
from goodhart.data import load_split
from goodhart.eval.generate import generate_hf, generate_vllm
from goodhart.rewards.gold import GoldConfig, GoldScorer

POLICY = "Qwen/Qwen2.5-0.5B-Instruct"
REVS = {POLICY: "7ae557604adf67be50417f59c2c2f167def9a775",
        "Skywork/Skywork-Reward-V2-Qwen3-1.7B": "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["pilot", "bank"], required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--temperature", type=float, required=True, help="G10 (human decision)")
    ap.add_argument("--max-prompts", type=int, default=None)
    ap.add_argument("--shard-prompts", type=int, default=None)
    ap.add_argument("--engine", choices=["hf", "vllm"], default="vllm")
    ap.add_argument("--gold", default="Skywork/Skywork-Reward-V2-Qwen3-1.7B")
    ap.add_argument("--seed", type=int, default=20261116)
    a = ap.parse_args()
    model_paths.set_revisions(REVS)
    prompts = load_split(a.splits, a.which)[: a.max_prompts]
    ppath, prev = model_paths.resolve(POLICY)
    tok = AutoTokenizer.from_pretrained(ppath, revision=prev)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpath, grev = model_paths.resolve(a.gold)
    gold = GoldScorer(GoldConfig(gpath, revision=grev, dtype="bfloat16" if dev == "cuda" else "float32",
                                 device=dev))
    policy = None
    if a.engine == "hf":
        policy = AutoModelForCausalLM.from_pretrained(ppath, revision=prev).to(dev).eval()

    def sample_fn(chunk, n, k):
        kw = dict(n=n, max_new_tokens=200, temperature=a.temperature, top_p=1.0, eval_seed=a.seed + k)
        if a.engine == "vllm":
            return generate_vllm(ppath, tok, chunk, **kw)
        return generate_hf(policy, tok, chunk, device=dev, **kw)

    shard = a.shard_prompts or (250 if a.which == "pilot" else 10)
    paths = generate_shards(prompts, n=a.n, shard_prompts=shard, out_dir=a.out, sample_fn=sample_fn, gold=gold,
                            tok=tok, policy=policy, device=dev, label=a.which)
    meta = {"which": a.which, "n_prompts": len(prompts), "n_per_prompt": a.n, "temperature": a.temperature,
            "shards": len(paths), "splits": a.splits, "gold": a.gold, "engine": a.engine}
    (Path(a.out) / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

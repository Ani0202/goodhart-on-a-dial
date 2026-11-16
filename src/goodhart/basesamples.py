"""Base-policy samples for the calibration pilot and the best-of-256 bank (resumable, sharded).

Rows (one per sample, jsonl.gz shards): prompt_id, sample_idx, completion, n_tokens, n_words,
truncated, U, mk_<m>_count / _rate_tok / _rate_word for every candidate marker (docs/eval_schema.md
sample-row fields without KL). A shard is written atomically and is skipped on rerun.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from goodhart.eval.pipeline import read_samples, score_samples, write_samples


def shard_path(out_dir: str | Path, k: int) -> Path:
    return Path(out_dir) / "eval" / f"samples_step_{k:05d}.jsonl.gz"


def generate_shards(prompts: Sequence[dict], *, n: int, shard_prompts: int, out_dir: str | Path,
                    sample_fn: Callable[[Sequence[dict], int, int], list], gold, tok, policy=None, device="cpu",
                    label: str = "base") -> list[Path]:
    """``sample_fn(prompt_chunk, n, shard_index) -> list[EvalSample]`` (HF or vLLM)."""
    paths = []
    for k, i in enumerate(range(0, len(prompts), shard_prompts)):
        p = shard_path(out_dir, k)
        if not p.exists():
            chunk = prompts[i : i + shard_prompts]
            samples = sample_fn(chunk, n, k)
            rows = score_samples(samples, policy=policy, ref=policy, gold=gold, pad_id=tok.pad_token_id,
                                 run_id=label, step=k, device=device, compute_kl=False)
            for r in rows:
                for key in ("kl_analytic", "kl_k1", "kl_k3", "run_id", "step"):
                    r.pop(key, None)
            write_samples(out_dir, k, rows)
        paths.append(p)
    return paths


def iter_rows(out_dir: str | Path) -> Iterator[dict]:
    for p in sorted((Path(out_dir) / "eval").glob("samples_step_*.jsonl.gz")):
        yield from read_samples(p)

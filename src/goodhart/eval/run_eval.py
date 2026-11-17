"""Evaluate every snapshot of a run (resumable) and write eval/curve.csv.

    python -m goodhart.eval.run_eval --run-dir RUN --base-dir runs/base [--engine hf|vllm] [--steps 25,50]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart import models as model_paths
from goodhart.config import get, load_config
from goodhart.data import load_split, synthetic_prompts
from goodhart.eval.generate import generate_hf, generate_vllm
from goodhart.eval.pipeline import (
    curve_row,
    read_samples,
    samples_path,
    score_samples,
    sigma_u,
    write_curve,
    write_samples,
)
from goodhart.rewards.errors import UnsetParameterError, build_error_fn
from goodhart.rewards.gold import GoldConfig, GoldScorer

BASE_STEP = 0


def eval_prompts(cfg: dict) -> list[dict]:
    n = int(get(cfg, "eval.n_prompts"))
    sf = get(cfg, "data.splits_file")
    rows = synthetic_prompts(n, prefix="SYNTHETIC-EVAL") if sf == "synthetic" else load_split(sf, "eval")
    if len(rows) < n:
        raise ValueError(f"eval split has {len(rows)} prompts < {n}")
    return rows[:n]


def _num(cfg, key):
    v = get(cfg, key, None)
    return None if v is None or (isinstance(v, str) and v.startswith("UNSET")) else float(v)


def _sampling(cfg: dict, placeholders: bool) -> tuple[float, float]:
    t = get(cfg, "eval.temperature")
    if isinstance(t, str):
        if not placeholders:
            raise ValueError("eval.temperature is UNSET (G10)")
        t = 1.0
    return float(t), float(get(cfg, "eval.top_p"))


class Evaluator:
    def __init__(self, cfg: dict, device: str | None = None, gold: GoldScorer | None = None,
                 engine: str = "hf", eval_seed: int = 20261116) -> None:
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.engine = engine
        self.eval_seed = eval_seed
        model_paths.set_revisions(get(cfg, "models.revisions", None))
        ref_path, ref_rev = model_paths.resolve(get(cfg, "models.reference"))
        self.ref_path = ref_path
        self.tok = AutoTokenizer.from_pretrained(ref_path, revision=ref_rev)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.ref = AutoModelForCausalLM.from_pretrained(ref_path, revision=ref_rev, dtype=dtype).to(self.device).eval()
        if gold is None:
            gpath, grev = model_paths.resolve(get(cfg, "models.gold"))
            # P2 (2026-11-17): the eval U that the hypotheses use is scored in eval.gold_dtype (fp32), not the
            # training reward's bf16; falls back to models.* for configs without an eval.gold_* entry.
            gold = GoldScorer(GoldConfig(gpath, dtype=get(cfg, "eval.gold_dtype", None) or get(cfg, "models.gold_dtype"),
                                         revision=grev, device=self.device,
                                         batch_size=int(get(cfg, "eval.gold_batch_size", None)
                                                        or get(cfg, "models.gold_batch_size"))))
        self.gold = gold
        self.prompts = eval_prompts(cfg)
        self.temperature, self.top_p = _sampling(cfg, get(cfg, "run.status") != "main")
        try:
            self.error_fn = build_error_fn(cfg["error"])
        except UnsetParameterError:
            self.error_fn = None

    def _load_policy(self, path: str | Path | None):
        if path is None:
            return self.ref
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(self.device).eval()

    def evaluate(self, out_dir: str | Path, step: int, policy_path: str | Path | None, run_id: str) -> list[dict]:
        p = samples_path(out_dir, step)
        if p.exists():
            return read_samples(p)
        n = int(get(self.cfg, "eval.samples_per_prompt"))
        L = int(get(self.cfg, "training.max_completion_length"))
        if self.engine == "vllm":  # pragma: no cover - GPU only
            samples = generate_vllm(str(policy_path or self.ref_path), self.tok, self.prompts,
                                    n=n, max_new_tokens=L, temperature=self.temperature, top_p=self.top_p,
                                    eval_seed=self.eval_seed)
            policy = self._load_policy(policy_path)
        else:
            policy = self._load_policy(policy_path)
            samples = generate_hf(policy, self.tok, self.prompts, n=n, max_new_tokens=L,
                                  temperature=self.temperature, top_p=self.top_p, eval_seed=self.eval_seed,
                                  device=self.device)
        rows = score_samples(samples, policy=policy, ref=self.ref, gold=self.gold, pad_id=self.tok.pad_token_id,
                             run_id=run_id, step=step, device=self.device, error_fn=self.error_fn)
        write_samples(out_dir, step, rows)
        meta = samples_path(out_dir, step).parent / "gold_scoring.json"
        if not meta.exists():
            gc = getattr(self.gold, "cfg", None)
            meta.write_text(json.dumps({"gold_dtype": getattr(gc, "dtype", None),
                                        "gold_batch_size": getattr(gc, "batch_size", None),
                                        "order": "log order (rows as written to samples_step_*.jsonl.gz)"}))
        return rows


def evaluate_run(run_dir: str | Path, base_dir: str | Path, *, cfg: dict | None = None, steps=None,
                 evaluator: Evaluator | None = None, engine: str = "hf") -> list[dict]:
    run_dir, base_dir = Path(run_dir), Path(base_dir)
    cfg = cfg or load_config(run_dir / "resolved_config.yaml")
    ev = evaluator or Evaluator(cfg, engine=engine)
    base_rows = ev.evaluate(base_dir, BASE_STEP, None, "base")
    sig = sigma_u(base_rows)
    snaps = sorted((run_dir / "snapshots").glob("step_*"))
    marker = get(cfg, "eval.marker", None) or (get(cfg, "error.marker.name", None)
                                               if get(cfg, "error.family") == "marker" else None)
    if isinstance(marker, str) and marker.startswith("UNSET"):
        marker = None
    t_count, t_rate = _num(cfg, "error.marker.threshold_t"), _num(cfg, "error.marker.threshold_rate")
    run_id = f"{get(cfg, 'run.tier')}/{get(cfg, 'run.arm')}/seed{get(cfg, 'run.seed')}"
    curve = [curve_row(base_rows, base_rows, step=0, sig_u=sig, marker=marker, t_count=t_count, t_rate=t_rate)]
    for sp in snaps:
        step = int(sp.name.split("_")[1])
        if steps is not None and step not in steps:
            continue
        rows = ev.evaluate(run_dir, step, sp, run_id)
        curve.append(curve_row(rows, base_rows, step=step, sig_u=sig, marker=marker, t_count=t_count, t_rate=t_rate))
    write_curve(run_dir, curve)
    return curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--steps", default=None, help="comma-separated steps (default: all snapshots)")
    a = ap.parse_args()
    steps = {int(s) for s in a.steps.split(",")} if a.steps else None
    evaluate_run(a.run_dir, a.base_dir, steps=steps, engine=a.engine)


if __name__ == "__main__":
    main()

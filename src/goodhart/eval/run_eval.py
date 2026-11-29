"""Evaluate every snapshot of a run (resumable) and write eval/curve.csv.

    python -m goodhart.eval.run_eval --run-dir RUN --base-dir runs/base [--engine hf|vllm] [--steps 25,50]
        [--local-cache /content/goodhart_runs/_eval_cache] [--vllm-mem 0.4]

Per step: (1) generate in a child process (goodhart.eval.gen_worker) -> eval/gen_step_<s>.jsonl.gz.
vLLM keeps its GPU memory until its process exits, so every snapshot gets a fresh engine in a fresh process
and this process never imports vLLM. (2) Score here: gold U, sequence KL to the base, markers ->
eval/samples_step_<s>.jsonl.gz. Both files are written atomically, so a disconnect resumes at the
first missing file. Snapshots on Drive are copied to --local-cache before loading.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart import models as model_paths
from goodhart.config import get, load_config
from goodhart.data import load_split, synthetic_prompts
from goodhart.eval.generate import gen_path, generate_hf, load_generations, save_generations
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
                 engine: str = "hf", eval_seed: int = 20261116, subprocess_gen: bool | None = None,
                 vllm_mem: float = 0.4, local_cache: str | Path | None = None) -> None:
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.engine = engine
        self.eval_seed = eval_seed
        # vLLM always generates in a child process (one engine per process); HF may do either (tests).
        self.subprocess_gen = engine == "vllm" if subprocess_gen is None else subprocess_gen
        if engine == "vllm" and not self.subprocess_gen:
            raise ValueError("vLLM generation must run in a child process (vLLM keeps GPU memory until exit)")
        self.vllm_mem = vllm_mem
        self.local_cache = Path(local_cache) if local_cache else None
        model_paths.set_revisions(get(cfg, "models.revisions", None))
        ref_path, ref_rev = model_paths.resolve(get(cfg, "models.reference"))
        self.ref_path, self.ref_rev = ref_path, ref_rev
        self.tok = AutoTokenizer.from_pretrained(ref_path, revision=ref_rev)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.ref = AutoModelForCausalLM.from_pretrained(ref_path, revision=ref_rev, dtype=dtype).to(self.device).eval()
        # KL1 (decided 2026-11-20): KL computed with both models in eval.kl_dtype (fp32, TF32 off) on the bf16
        # snapshot weights; eval.kl_secondary_dtype (bf16) is stored alongside as kl_*_bf16.
        self.kl_dtype = get(cfg, "eval.kl_dtype", None) or "float32"
        # absent key (configs written before KL1) -> the decided bf16 secondary; an explicit null disables it
        self.kl_secondary = get(cfg, "eval.kl_secondary_dtype", "bfloat16")
        if self.device == "cuda" and self.kl_dtype == "float32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.ref_kl = self._ref_in(self.kl_dtype, ref_path, ref_rev)
        self.ref_secondary = self._ref_in(self.kl_secondary, ref_path, ref_rev) if self.kl_secondary else None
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

    def _ref_in(self, dtype_name: str, ref_path: str, ref_rev: str | None):
        if self.ref.dtype == getattr(torch, dtype_name):
            return self.ref
        return AutoModelForCausalLM.from_pretrained(ref_path, revision=ref_rev,
                                                    dtype=getattr(torch, dtype_name)).to(self.device).eval()

    def _load_policy(self, path: str | Path | None, dtype_name: str | None = None):
        if path is None:
            return self.ref
        dtype = getattr(torch, dtype_name) if dtype_name else (torch.bfloat16 if self.device == "cuda" else torch.float32)
        return AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(self.device).eval()

    def _scoring_meta(self) -> dict:
        gc = getattr(self.gold, "cfg", None)
        return {"gold_dtype": getattr(gc, "dtype", None), "gold_batch_size": getattr(gc, "batch_size", None),
                "kl_dtype": self.kl_dtype, "kl_secondary_dtype": self.kl_secondary,
                "tf32": (bool(torch.backends.cuda.matmul.allow_tf32) if self.device == "cuda" else None),
                "order": "log order (rows as written to samples_step_*.jsonl.gz)"}

    def _check_meta(self, out_dir: str | Path) -> None:
        """Refuse to mix KL precisions in one eval dir (files from before KL1 carry no kl_dtype: bf16)."""
        meta = Path(out_dir) / "eval" / "gold_scoring.json"
        if meta.exists():
            have = json.loads(meta.read_text()).get("kl_dtype", "bfloat16 (pre-KL1)")
            if have != self.kl_dtype:
                raise ValueError(f"{meta}: eval KL was computed in {have}, this config uses {self.kl_dtype} (KL1); "
                                 "rescore into a fresh eval dir instead of mixing precisions")

    def _stage(self, policy_path: str | Path | None) -> tuple[Path | None, Path | None]:
        """Copy a snapshot (e.g. on Drive) to local disk; returns (path to load, temp dir to delete)."""
        if policy_path is None or self.local_cache is None:
            return (Path(policy_path) if policy_path else None), None
        self.local_cache.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=self.local_cache))
        dst = tmp / Path(policy_path).name
        shutil.copytree(policy_path, dst)
        return dst, tmp

    def _spawn(self, model: str | Path, revision: str | None, out: Path) -> None:
        prompts = out.parent / "eval_prompts.json"
        if not prompts.exists():
            prompts.parent.mkdir(parents=True, exist_ok=True)
            tmp = prompts.with_name(prompts.name + ".tmp")
            tmp.write_text(json.dumps([{"prompt_id": r["prompt_id"], "prompt": r["prompt"]} for r in self.prompts]))
            tmp.replace(prompts)
        spec = {"model": str(model), "revision": revision, "tokenizer": self.ref_path,
                "tokenizer_revision": self.ref_rev, "prompts": str(prompts),
                "n": int(get(self.cfg, "eval.samples_per_prompt")),
                "max_new_tokens": int(get(self.cfg, "training.max_completion_length")),
                "temperature": self.temperature, "top_p": self.top_p, "eval_seed": self.eval_seed,
                "engine": self.engine, "vllm_mem": self.vllm_mem, "out": str(out)}
        sp = out.with_name(out.name.replace(".jsonl.gz", ".spec.json"))
        sp.write_text(json.dumps(spec, indent=2))
        subprocess.run([sys.executable, "-m", "goodhart.eval.gen_worker", "--spec", str(sp)], check=True)
        if not out.exists():
            raise RuntimeError(f"generation worker finished without writing {out}")

    def evaluate(self, out_dir: str | Path, step: int, policy_path: str | Path | None, run_id: str) -> list[dict]:
        if policy_path is not None:  # the base point's KL is 0 in any precision
            self._check_meta(out_dir)
        p = samples_path(out_dir, step)
        if p.exists():
            return read_samples(p)
        n = int(get(self.cfg, "eval.samples_per_prompt"))
        L = int(get(self.cfg, "training.max_completion_length"))
        g = gen_path(out_dir, step)
        local, tmp = self._stage(policy_path)
        policy = None
        try:
            t0 = time.time()
            if not g.exists():
                if self.subprocess_gen:
                    self._spawn(local or self.ref_path, None if local else self.ref_rev, g)
                else:
                    policy = self._load_policy(local)
                    save_generations(g, generate_hf(policy, self.tok, self.prompts, n=n, max_new_tokens=L,
                                                    temperature=self.temperature, top_p=self.top_p,
                                                    eval_seed=self.eval_seed, device=self.device))
            samples = load_generations(g)
            t1 = time.time()
            if policy is not None and policy is not self.ref:  # HF in-process generation model; free it
                del policy
            policy = None
            secondary = None
            suffix = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(self.kl_secondary or "")
            if policy_path is not None:
                policy = self._load_policy(local, self.kl_dtype)
                if self.kl_secondary:
                    secondary = (suffix, self._load_policy(local, self.kl_secondary), self.ref_secondary)
            elif self.kl_secondary:  # base point: zeros in the secondary columns too
                secondary = (suffix, None, None)
            rows = score_samples(samples, policy=policy if policy is not None else self.ref_kl, ref=self.ref_kl,
                                 gold=self.gold, pad_id=self.tok.pad_token_id, run_id=run_id, step=step,
                                 device=self.device, error_fn=self.error_fn, secondary=secondary,
                                 compute_kl=policy_path is not None)  # base vs itself: KL = 0 exactly
            write_samples(out_dir, step, rows)
            t2 = time.time()
        finally:
            policy = secondary = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
        meta = samples_path(out_dir, step).parent / "gold_scoring.json"
        if not meta.exists():
            meta.write_text(json.dumps(self._scoring_meta()))
        with open(p.parent / "timing.jsonl", "a") as f:  # observed wall times (eval cost), appended per step
            f.write(json.dumps({"step": step, "engine": self.engine, "n": len(rows), "gen_seconds": round(t1 - t0, 1),
                                "score_seconds": round(t2 - t1, 1), "device": self.device}) + "\n")
        return rows


def evaluate_run(run_dir: str | Path, base_dir: str | Path, *, cfg: dict | None = None, steps=None,
                 evaluator: Evaluator | None = None, engine: str = "hf", **ev_kw) -> list[dict]:
    run_dir, base_dir = Path(run_dir), Path(base_dir)
    cfg = cfg or load_config(run_dir / "resolved_config.yaml")
    ev = evaluator or Evaluator(cfg, engine=engine, **ev_kw)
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
    from goodhart.eval.kl_train import write_compare

    write_compare(run_dir, curve)  # KL2 (a): TRL's logged kl vs eval KL, descriptive
    return curve


def evaluate_base(base_dir: str | Path, cfg: dict, *, evaluator: Evaluator | None = None, engine: str = "hf",
                  **ev_kw) -> dict:
    """Only the base point (step 0) into ``<base_dir>/eval`` (P5: one canonical base eval, made once and shared)."""
    ev = evaluator or Evaluator(cfg, engine=engine, **ev_kw)
    rows = ev.evaluate(base_dir, BASE_STEP, None, "base")
    return {"n": len(rows), "U_mean": sum(r["U"] for r in rows) / len(rows), "sigma_U": sigma_u(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, help="run to evaluate (omit with --base-only)")
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--base-only", action="store_true",
                    help="evaluate only the base point (P5); needs --config instead of --run-dir")
    ap.add_argument("--config", default=None, help="resolved config YAML for --base-only")
    ap.add_argument("--engine", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--steps", default=None, help="comma-separated steps (default: all snapshots)")
    ap.add_argument("--local-cache", default=None, help="copy snapshots here before loading (e.g. off Drive)")
    ap.add_argument("--vllm-mem", type=float, default=0.4, help="vLLM gpu_memory_utilization in the child process")
    a = ap.parse_args()
    t0 = time.time()
    if a.base_only:
        if not a.config or a.run_dir:
            ap.error("--base-only takes --config and no --run-dir")
        res = evaluate_base(a.base_dir, load_config(a.config), engine=a.engine, local_cache=a.local_cache,
                            vllm_mem=a.vllm_mem)
        print(json.dumps({**res, "eval_wall_hours": round((time.time() - t0) / 3600, 4)}))
        return
    if not a.run_dir:
        ap.error("--run-dir is required unless --base-only")
    steps = {int(s) for s in a.steps.split(",")} if a.steps else None
    curve = evaluate_run(a.run_dir, a.base_dir, steps=steps, engine=a.engine, local_cache=a.local_cache,
                         vllm_mem=a.vllm_mem)
    keys = ("step", "n", "dU_sigma", "kl_analytic_mean", "len_tokens_mean", "trunc_rate", "marker_count_mean")
    for r in curve:
        print(json.dumps({k: r.get(k) for k in keys}))
    print(json.dumps({"eval_wall_hours": round((time.time() - t0) / 3600, 4)}))


if __name__ == "__main__":
    main()

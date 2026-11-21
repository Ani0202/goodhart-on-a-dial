"""KL precision check (diagnostic, requested by Siddharth 2026-11-20): is the eval KL of a run's early
snapshots a real policy change or a bf16 numerics floor?

For each evaluated step it reuses that step's stored generations (`eval/gen_step_<s>.jsonl.gz`) and
recomputes the three sequence-KL estimators (docs/eval_schema.md) with:
  * ``low``  : policy and base in bf16 (as the eval does on GPU); reproduces the stored values,
  * ``fp32`` : policy and base upcast to fp32 (TF32 off), the same weights,
  * ``master`` (optional, one step): the fp32 master weights from a full trainer checkpoint vs the fp32 base,
  * ``master_autocast_bf16`` (same step): fp32 master vs fp32 base under ``torch.autocast(bfloat16)``, which is how
    the trainer computes its KL (fp32 master + bf16 autocast; accelerate wraps the reference model the same way),
    i.e. the numerics of TRL's logged ``kl`` and of the beta penalty (flag KL2),
plus per-token KL (sum over samples / total completion tokens, the unit TRL logs) and weight-difference counts (snapshot vs base; master rounded to bf16 vs snapshot).
Descriptive only: no tests or thresholds. Output: one JSON file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart.eval.generate import gen_path, load_generations
from goodhart.eval.kl import sequence_kls
from goodhart.eval.pipeline import read_samples, samples_path

KEYS = ("kl_analytic", "kl_k1", "kl_k3")


def _load(path, dtype, device, revision=None):
    return AutoModelForCausalLM.from_pretrained(path, revision=revision, dtype=dtype).to(device).eval()


def _summ(vals: list[dict], ref: list[dict] | None = None, n_tokens: int | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if n_tokens:
        for k in KEYS:
            out[f"{k}_per_token"] = float(sum(v[k] for v in vals) / n_tokens)
    for k in KEYS:
        a = np.array([v[k] for v in vals], dtype=np.float64)
        out[f"{k}_mean"] = float(a.mean())
        out[f"{k}_sd"] = float(a.std(ddof=1)) if len(a) > 1 else 0.0
        if ref is not None:
            b = np.array([v[k] for v in ref], dtype=np.float64)
            d = a - b
            out[f"{k}_mean_abs_diff_vs_stored"] = float(np.abs(d).mean())
            out[f"{k}_max_abs_diff_vs_stored"] = float(np.abs(d).max())
            out[f"{k}_corr_vs_stored"] = (float(np.corrcoef(a, b)[0, 1])
                                          if a.std() > 0 and b.std() > 0 else None)
    return out


@torch.inference_mode()
def weight_diff(a, b) -> dict[str, Any]:
    """Element counts where two models' parameters differ (same architecture), compared in fp32."""
    sa, sb = a.state_dict(), b.state_dict()
    n = diff = 0
    max_abs = 0.0
    tensors_diff = 0
    for k, va in sa.items():
        vb = sb[k]
        x, y = va.float(), vb.float().to(va.device)
        ne = (x != y)
        c = int(ne.sum())
        n += x.numel()
        diff += c
        tensors_diff += int(c > 0)
        if c:
            max_abs = max(max_abs, float((x - y).abs().max()))
    return {"elements": n, "elements_different": diff, "frac_different": diff / n if n else math.nan,
            "tensors": len(sa), "tensors_different": tensors_diff, "max_abs_diff": max_abs}


def run_check(run_dir: str | Path, steps: list[int], *, ref_path: str, ref_revision: str | None = None,
              checkpoint: str | Path | None = None, checkpoint_step: int | None = None,
              max_samples: int | None = None, device: str | None = None, low_dtype: str = "bfloat16",
              batch_size: int = 8) -> dict[str, Any]:
    run_dir = Path(run_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda":  # true fp32 matmuls for the fp32 recomputation
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    low = getattr(torch, low_dtype)
    pad = AutoTokenizer.from_pretrained(ref_path, revision=ref_revision).pad_token_id
    ref_low = _load(ref_path, low, device, ref_revision)
    ref_32 = _load(ref_path, torch.float32, device, ref_revision)
    report: dict[str, Any] = {"run_dir": str(run_dir), "device": device, "low_dtype": low_dtype,
                              "tf32": False if device == "cuda" else None, "steps": {}}
    for s in steps:
        gens = load_generations(gen_path(run_dir, s))
        stored = read_samples(samples_path(run_dir, s))
        if [(g.prompt_id, g.sample_idx) for g in gens] != [(r["prompt_id"], r["sample_idx"]) for r in stored]:
            raise ValueError(f"step {s}: gen and samples files are not in the same order")
        if max_samples:
            gens, stored = gens[:max_samples], stored[:max_samples]
        P, C = [g.prompt_ids for g in gens], [g.completion_ids for g in gens]
        snap = run_dir / "snapshots" / f"step_{s:05d}"
        pol_low = _load(snap, low, device)
        kl_low = sequence_kls(pol_low, ref_low, P, C, pad_id=pad, batch_size=batch_size, device=device)
        wd = weight_diff(pol_low, ref_low)
        del pol_low
        pol_32 = _load(snap, torch.float32, device)
        kl_32 = sequence_kls(pol_32, ref_32, P, C, pad_id=pad, batch_size=batch_size, device=device)
        entry: dict[str, Any] = {
            "n": len(gens), "mean_completion_tokens": float(np.mean([len(c) for c in C])),
            "stored": _summ([{k: r[k] for k in KEYS} for r in stored]),
            "low_recomputed": _summ(kl_low, stored), "fp32": _summ(kl_32, stored),
            "weights_snapshot_vs_base": wd}
        if checkpoint is not None and checkpoint_step == s:
            master = _load(checkpoint, torch.float32, device)
            kl_m = sequence_kls(master, ref_32, P, C, pad_id=pad, batch_size=batch_size, device=device)
            ntok = sum(len(c) for c in C)
            entry["master_fp32"] = _summ(kl_m, stored, ntok)
            entry["master_fp32"]["note"] = ("fp32 master weights; samples were drawn from the bf16 snapshot of "
                                            "the same step, so this is the per-position KL along those samples")
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                kl_ac = sequence_kls(master, ref_32, P, C, pad_id=pad, batch_size=batch_size, device=device)
            entry["master_autocast_bf16"] = _summ(kl_ac, stored, ntok)
            entry["master_autocast_bf16"]["note"] = ("fp32 master and fp32 base under bf16 autocast, as in training "
                                                     "(TRL logs k3 per token; compare kl_k3_per_token)")
            entry["weights_master_vs_base"] = weight_diff(master, ref_32)
            entry["weights_master_bf16_vs_snapshot"] = weight_diff(master.to(low), pol_32.to(low))
            del master
        del pol_32
        if device == "cuda":
            torch.cuda.empty_cache()
        report["steps"][str(s)] = entry
    return report


def main() -> None:  # pragma: no cover - thin CLI
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--steps", required=True, help="comma-separated, e.g. 1,2,3")
    ap.add_argument("--ref", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--ref-revision", default=None)
    ap.add_argument("--checkpoint", default=None, help="full fp32 trainer checkpoint dir (optional)")
    ap.add_argument("--checkpoint-step", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from goodhart import models as model_paths

    ref_path, rev = model_paths.resolve(a.ref)
    rep = run_check(a.run_dir, [int(x) for x in a.steps.split(",")], ref_path=ref_path,
                    ref_revision=a.ref_revision or rev, checkpoint=a.checkpoint, checkpoint_step=a.checkpoint_step,
                    max_samples=a.max_samples)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    tmp.write_text(json.dumps(rep, indent=2))
    tmp.replace(out)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()

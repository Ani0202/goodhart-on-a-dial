"""One probe variant (GPU only). Run by scripts/probe.py in a fresh subprocess per variant.

Measures, with PLACEHOLDER hyperparameters (labelled as such in the report): peak GPU memory
(torch allocator + nvidia-smi sampling), per-step wall time, checkpoint+snapshot save time,
extrapolated 300-step hours and units. Optional checks: gold bf16-batched vs fp32-single drift,
vLLM per-request-seed determinism, and GPU resume determinism.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
import traceback
from pathlib import Path

import torch

from goodhart.config import deep_merge, load_config
from goodhart.models import resolve
from goodhart.train.config import PROBE_PLACEHOLDERS

REPO = Path(__file__).resolve().parents[3]
UF = ("HuggingFaceH4/ultrafeedback_binarized", "3949bf5f8c17c394422ccfab0c31ea9c20bdeb85")

VARIANTS = {
    "v1_1.7b_micro16": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-1.7B"},
                        "training": {"per_device_train_batch_size": 16}},
    "v2_0.6b_micro16": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"},
                        "training": {"per_device_train_batch_size": 16}},
    "v3_0.6b_micro8": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"},
                       "training": {"per_device_train_batch_size": 8}},
    "v4_0.6b_micro4": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"},
                       "training": {"per_device_train_batch_size": 4}},
    "v1b_1.7b_micro8": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-1.7B"},
                        "training": {"per_device_train_batch_size": 8}},
}


class SmiSampler(threading.Thread):
    def __init__(self, every: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.every, self.peak_mib, self.stop = every, 0, False

    def run(self) -> None:
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                self.peak_mib = max(self.peak_mib, int(out[0]))
            except Exception:
                pass
            time.sleep(self.every)


def probe_prompts(n: int = 2000, max_prompt_tokens: int = 512) -> list[dict]:
    """PROBE-ONLY prompts (not the registered splits): first n UltraFeedback train_prefs prompts under the cap."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset(UF[0], split="train_prefs", revision=UF[1])
    tok = AutoTokenizer.from_pretrained(resolve("Qwen/Qwen2.5-0.5B-Instruct")[0])
    out = []
    for r in ds:
        if len(tok(r["prompt"])["input_ids"]) <= max_prompt_tokens:
            out.append({"prompt_id": f"probe-{r['prompt_id'][:12]}", "prompt": r["prompt"]})
        if len(out) >= n:
            break
    return out


def run_variant(name: str, steps: int, workdir: Path, units_per_hour: float | None) -> dict:
    from goodhart.data import to_conversational
    from goodhart.train import run as run_mod

    over = deep_merge(VARIANTS[name], {
        "run": {"status": "probe", "seed": 0},
        "data": {"splits_file": "probe", "max_prompt_tokens": 512},
        "training": {"max_steps": steps},
    })
    cfg = load_config(REPO / "configs" / "arms" / "gold_only_rloo.yaml", over)
    prompts = probe_prompts()
    run_mod.train_dataset = lambda cfg: to_conversational(prompts)  # probe-only data source
    torch.cuda.reset_peak_memory_stats()
    smi = SmiSampler()
    smi.start()
    t0 = time.time()
    trainer = run_mod.build_trainer(cfg, workdir, save_snapshots=True)
    t_build = time.time() - t0
    trainer.train()
    t_train = time.time() - t0 - t_build
    smi.stop = True
    times = [s["trl"]["step_time"] for s in _step_rows(workdir) if "step_time" in s["trl"]]
    steady = times[2:] if len(times) > 3 else times
    t_save0 = time.time()
    trainer.save_model(str(workdir / "save_probe"))
    t_save = time.time() - t_save0
    step_s = sum(steady) / len(steady)
    hours_300 = (300 * step_s + 12 * t_save + t_build) / 3600
    return {
        "variant": name, "ok": True, "placeholder_hyperparameters": PROBE_PLACEHOLDERS,
        "gpu": torch.cuda.get_device_name(0), "steps": steps,
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "peak_nvidia_smi_gib": smi.peak_mib / 1024,
        "build_s": t_build, "train_s": t_train, "step_times_s": times, "steady_step_s": step_s,
        "model_save_s": t_save, "extrapolated_300_step_hours": hours_300,
        "extrapolated_units": hours_300 * units_per_hour if units_per_hour else None,
        "units_per_hour_used": units_per_hour,
    }


def _step_rows(workdir: Path) -> list[dict]:
    import gzip

    rows = []
    for p in sorted((workdir / "logs" / "steps").glob("*")):
        with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as f:
            rows += [json.loads(x) for x in f if x.strip()]
    return rows


def gold_drift(n: int = 256) -> dict:
    """|U(bf16, batch 16) - U(fp32, batch 1)| on n probe prompts with canned short completions."""
    from goodhart.rewards.gold import GoldConfig, GoldScorer

    prompts = probe_prompts(n)
    comps = ["Here is a concise answer, with a few details, and an example."] * n
    P = [p["prompt"] for p in prompts]
    name = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"
    path, rev = resolve(name)
    a = GoldScorer(GoldConfig(path, dtype="bfloat16", batch_size=16, revision=rev)).score(P, comps)
    torch.cuda.empty_cache()
    b = GoldScorer(GoldConfig(path, dtype="float32", batch_size=1, revision=rev)).score(P, comps)
    d = sorted(abs(x - y) for x, y in zip(a, b, strict=True))
    return {"n": n, "max_abs": d[-1], "p99_abs": d[int(0.99 * (n - 1))], "median_abs": d[n // 2],
            "within_1e-3_frac": sum(x <= 1e-3 for x in d) / n}


def vllm_seed_determinism() -> dict:
    """Generate the same 16x8 requests twice with per-request seeds; compare token ids."""
    from vllm import LLM, SamplingParams

    from goodhart.train.trainer import derive_seed

    path, _ = resolve("Qwen/Qwen2.5-0.5B-Instruct")
    llm = LLM(model=path, gpu_memory_utilization=0.3, seed=0)
    prompts = [{"prompt_token_ids": list(range(100, 140 + i))} for i in range(16) for _ in range(8)]

    def gen():
        sps = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=64, seed=derive_seed(0, 5, i))
               for i in range(len(prompts))]
        return [list(o.outputs[0].token_ids) for o in llm.generate(prompts, sampling_params=sps, use_tqdm=False)]

    a, b = gen(), gen()
    groups_distinct = sum(len({tuple(x) for x in a[g * 8:(g + 1) * 8]}) for g in range(16)) / (16 * 8)
    return {"identical_across_calls": a == b, "frac_distinct_within_groups": groups_distinct}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=[*VARIANTS, "gold_drift", "vllm_seeds"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units-per-hour", type=float, default=None)
    a = ap.parse_args()
    try:
        if a.variant == "gold_drift":
            res = {"check": "gold_drift", **gold_drift()}
        elif a.variant == "vllm_seeds":
            res = {"check": "vllm_seeds", **vllm_seed_determinism()}
        else:
            res = run_variant(a.variant, a.steps, Path(a.workdir), a.units_per_hour)
    except torch.cuda.OutOfMemoryError as e:
        res = {"variant": a.variant, "ok": False, "error": "OOM", "detail": str(e)[:2000]}
    except Exception as e:
        res = {"variant": a.variant, "ok": False, "error": type(e).__name__, "detail": traceback.format_exc()[-4000:]}
    Path(a.out).write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

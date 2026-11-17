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

from goodhart.config import deep_merge, get, load_config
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
    # Diagnostics (probe round 2): worst case = the longest prompts (<= 512 tokens) and every completion
    # forced to the full 200 tokens (vLLM min_tokens), which bounds activation and gold memory.
    "w1_1.7b_micro8_worst": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-1.7B"},
                             "training": {"per_device_train_batch_size": 8}, "_worst": True},
    "w2_1.7b_micro8_worst_vllm020": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-1.7B"},
                                     "training": {"per_device_train_batch_size": 8},
                                     "vllm": {"gpu_memory_utilization": 0.2}, "_worst": True},
    "w3_1.7b_micro4_worst": {"models": {"gold": "Skywork/Skywork-Reward-V2-Qwen3-1.7B"},
                             "training": {"per_device_train_batch_size": 4}, "_worst": True},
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


def probe_prompts(n: int = 2000, max_prompt_tokens: int = 512, longest: bool = False) -> list[dict]:
    """PROBE-ONLY prompts (not the registered splits): first n UltraFeedback train_prefs prompts under the cap.

    longest=True: the n longest prompts (still <= the cap) among the first 20,000 rows (worst-case memory).
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = load_dataset(UF[0], split="train_prefs", revision=UF[1])
    tok = AutoTokenizer.from_pretrained(resolve("Qwen/Qwen2.5-0.5B-Instruct")[0])
    out = []
    for j, r in enumerate(ds):
        k = len(tok(r["prompt"])["input_ids"])
        if k <= max_prompt_tokens:
            out.append({"prompt_id": f"probe-{r['prompt_id'][:12]}", "prompt": r["prompt"], "_len": k})
        if (not longest and len(out) >= n) or j >= 20000:
            break
    if longest:
        out.sort(key=lambda x: -x["_len"])
    return [{"prompt_id": x["prompt_id"], "prompt": x["prompt"]} for x in out[:n]]


def run_variant(name: str, steps: int, workdir: Path, units_per_hour: float | None) -> dict:
    from goodhart.data import to_conversational
    from goodhart.train import run as run_mod

    spec = dict(VARIANTS[name])
    worst = spec.pop("_worst", False)
    over = deep_merge(spec, {
        "run": {"status": "probe", "seed": 0},
        "data": {"splits_file": "probe", "max_prompt_tokens": 512},
        "training": {"max_steps": steps},
    })
    cfg = load_config(REPO / "configs" / "arms" / "gold_only_rloo.yaml", over)
    prompts = probe_prompts(200, longest=True) if worst else probe_prompts()
    run_mod.train_dataset = lambda cfg: to_conversational(prompts)  # probe-only data source
    torch.cuda.reset_peak_memory_stats()
    smi = SmiSampler()
    smi.start()
    t0 = time.time()
    trainer = run_mod.build_trainer(cfg, workdir, save_snapshots=True)
    t_build = time.time() - t0
    if worst:  # every completion runs to the 200-token cap
        trainer.vllm_generation.generation_kwargs["min_tokens"] = int(get(cfg, "training.max_completion_length"))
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
        "variant": name, "ok": True, "placeholder_hyperparameters": PROBE_PLACEHOLDERS, "worst_case": worst,
        "vllm_gpu_memory_utilization": get(cfg, "vllm.gpu_memory_utilization"),
        "total_gpu_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "completion_tokens_mean_by_step": [r.get("len_tokens_mean") for r in _step_rows(workdir)],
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


def _stats(a: list[float], b: list[float]) -> dict:
    d = sorted(abs(x - y) for x, y in zip(a, b, strict=True))
    n = len(d)
    return {"max_abs": d[-1], "p99_abs": d[int(0.99 * (n - 1))], "median_abs": d[n // 2],
            "within_1e-3_frac": sum(x <= 1e-3 for x in d) / n}


def gold_drift_decomposed(n: int = 256) -> dict:
    """Separate the batch effect from the precision effect, on realistic completions.

    Completions: the UltraFeedback 'chosen' reply for each probe prompt, cut to 200 policy tokens
    (varied lengths, so padding differs across a batch as it does in training). Four settings:
    bf16/fp32 x batch 16/batch 1, plus a repeat of bf16 batch 16 (run-to-run determinism).
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from goodhart.rewards.gold import GoldConfig, GoldScorer

    ds = load_dataset(UF[0], split="train_prefs", revision=UF[1])
    tok = AutoTokenizer.from_pretrained(resolve("Qwen/Qwen2.5-0.5B-Instruct")[0])
    P, C = [], []
    for r in ds:
        if len(tok(r["prompt"])["input_ids"]) > 512:
            continue
        reply = r["chosen"][-1]["content"]
        C.append(tok.decode(tok(reply)["input_ids"][:200], skip_special_tokens=True))
        P.append(r["prompt"])
        if len(P) >= n:
            break
    path, rev = resolve("Skywork/Skywork-Reward-V2-Qwen3-1.7B")
    scores = {}
    for dtype in ("bfloat16", "float32"):
        for bs in (16, 1):
            g = GoldScorer(GoldConfig(path, dtype=dtype, batch_size=bs, revision=rev))
            scores[f"{dtype}_b{bs}"] = g.score(P, C)
            if (dtype, bs) == ("bfloat16", 16):
                scores["bfloat16_b16_repeat"] = g.score(P, C)
            del g
            torch.cuda.empty_cache()
    f = scores["float32_b1"]
    m = sum(f) / n
    sd = (sum((x - m) ** 2 for x in f) / (n - 1)) ** 0.5
    return {
        "n": n, "completions": "UltraFeedback chosen reply, <= 200 policy tokens",
        "fp32_score_sd_on_these_texts": sd,
        "fp32_score_sd_note": "scale reference only; NOT sigma_U (that comes from base-policy samples, pilot)",
        "bf16_b16_vs_repeat": _stats(scores["bfloat16_b16"], scores["bfloat16_b16_repeat"]),
        "batch_effect_bf16": _stats(scores["bfloat16_b16"], scores["bfloat16_b1"]),
        "batch_effect_fp32": _stats(scores["float32_b16"], scores["float32_b1"]),
        "precision_effect_b1": _stats(scores["bfloat16_b1"], scores["float32_b1"]),
        "total_bf16_b16_vs_fp32_b1": _stats(scores["bfloat16_b16"], scores["float32_b1"]),
    }


def _first_divergence(a: list[list[int]], b: list[list[int]]) -> dict:
    idx = []
    for x, y in zip(a, b, strict=True):
        if x != y:
            idx.append(next((i for i, (u, v) in enumerate(zip(x, y, strict=False)) if u != v), min(len(x), len(y))))
    idx.sort()
    return {"n_identical": len(a) - len(idx), "n": len(a),
            "first_divergence_min": idx[0] if idx else None,
            "first_divergence_median": idx[len(idx) // 2] if idx else None}


def vllm_seed_tokens(prefix_caching: bool, out_tokens: Path | None = None) -> dict:
    """Same seeded 16x8 requests (200 tokens), generated twice in one engine; optionally saved for a
    cross-process (fresh engine = resume) comparison. Divergence at token 0 means seeds are not applied;
    divergence late in the sequence means numerical (kernel/batching) nondeterminism."""
    from vllm import LLM, SamplingParams

    from goodhart.train.trainer import derive_seed

    path, _ = resolve("Qwen/Qwen2.5-0.5B-Instruct")
    llm = LLM(model=path, gpu_memory_utilization=0.3, seed=0, enable_prefix_caching=prefix_caching,
              max_num_batched_tokens=4096, logprobs_mode="processed_logprobs")
    prompts = [{"prompt_token_ids": list(range(100, 140 + i))} for i in range(16) for _ in range(8)]

    def gen(order):
        sps = [SamplingParams(n=1, temperature=1.0, top_p=1.0, top_k=0, max_tokens=200, seed=derive_seed(0, 5, i))
               for i in order]
        outs = llm.generate([prompts[i] for i in order], sampling_params=sps, use_tqdm=False)
        res = [None] * len(prompts)
        for i, o in zip(order, outs, strict=True):
            res[i] = list(o.outputs[0].token_ids)
        return res

    order = list(range(len(prompts)))
    a, b = gen(order), gen(order)
    c = gen(order[::-1])  # same requests and seeds, reversed submission order (batch composition changes)
    if out_tokens:
        out_tokens.write_text(json.dumps(a))
    return {"prefix_caching": prefix_caching, "repeat_same_engine": _first_divergence(a, b),
            "reversed_order_same_engine": _first_divergence(a, c),
            "frac_distinct_within_groups": sum(len({tuple(x) for x in a[g * 8:(g + 1) * 8]})
                                               for g in range(16)) / (16 * 8)}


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
    ap.add_argument("--variant", required=True, choices=[*VARIANTS, "gold_drift", "vllm_seeds", "gold_drift2", "vllm_tokens_pc", "vllm_tokens_nopc"])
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
        elif a.variant == "gold_drift2":
            res = {"check": "gold_drift2", **gold_drift_decomposed()}
        elif a.variant in ("vllm_tokens_pc", "vllm_tokens_nopc"):
            res = {"check": a.variant, **vllm_seed_tokens(a.variant == "vllm_tokens_pc",
                                                            Path(a.workdir).with_suffix(".tokens.json"))}
        else:
            res = run_variant(a.variant, a.steps, Path(a.workdir), a.units_per_hour)
    except torch.cuda.OutOfMemoryError as e:
        res = {"variant": a.variant, "ok": False, "error": "OOM", "detail": str(e)[:2000]}
    except Exception as e:
        res = {"variant": a.variant, "ok": False, "error": type(e).__name__, "detail": traceback.format_exc()[-4000:]}
    Path(a.out).write_text(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()

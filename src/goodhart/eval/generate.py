"""Evaluation sampling: n samples per held-out prompt from a (snapshot) policy.

HF path (CPU/GPU): deterministic, seeded per (eval_seed, prompt index) so every snapshot is sampled
with the same RNG stream per prompt. vLLM path (GPU): per-request seeds from the same derivation.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import GenerationConfig

from goodhart.train.trainer import derive_seed


@dataclass
class EvalSample:
    prompt_id: str
    sample_idx: int
    prompt: str
    prompt_ids: list[int]
    completion_ids: list[int]
    completion: str
    truncated: bool


def chat_prompt_ids(tokenizer, prompt: str, system_prompt: str | None = None) -> list[int]:
    msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        {"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)


def eos_token_ids(model, tokenizer) -> list[int]:
    """Same EOS set as TRL GRPOTrainer: generation_config EOS ids plus the tokenizer EOS."""
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    ids = [] if ids is None else ([ids] if isinstance(ids, int) else list(ids))
    if tokenizer.eos_token_id not in ids:
        ids = [tokenizer.eos_token_id, *ids]
    return ids


def explicit_generation_config(*, temperature: float, top_p: float, max_new_tokens: int, eos_ids: list[int],
                               pad_id: int) -> GenerationConfig:
    """Fully explicit sampling config. The Qwen2.5 checkpoint's generation_config.json sets
    temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1; none of these may leak into eval."""
    return GenerationConfig(do_sample=True, temperature=temperature, top_p=top_p, top_k=0, min_p=None,
                            repetition_penalty=1.0, max_new_tokens=max_new_tokens, eos_token_id=eos_ids,
                            pad_token_id=pad_id, num_beams=1)


def _trim(ids: list[int], eos_ids: list[int], pad: int) -> tuple[list[int], bool]:
    out = []
    for t in ids:
        out.append(t)
        if t in eos_ids:
            return out, False
    while out and out[-1] == pad and pad not in eos_ids:
        out.pop()
    return out, True


@torch.inference_mode()
def generate_hf(model, tokenizer, prompts: Sequence[dict], *, n: int, max_new_tokens: int,
                temperature: float, top_p: float, eval_seed: int, device: str = "cpu",
                system_prompt: str | None = None) -> list[EvalSample]:
    pad = tokenizer.pad_token_id
    eos_ids = eos_token_ids(model, tokenizer)
    gcfg = explicit_generation_config(temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                                      eos_ids=eos_ids, pad_id=pad)
    out: list[EvalSample] = []
    for pi, row in enumerate(prompts):
        p_ids = chat_prompt_ids(tokenizer, row["prompt"], system_prompt)
        torch.manual_seed(derive_seed(eval_seed, 0, pi))
        x = torch.tensor([p_ids] * n, device=device)
        gen = model.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gcfg)
        for k in range(n):
            c, trunc = _trim(gen[k, len(p_ids):].tolist(), eos_ids, pad)
            text = tokenizer.decode(c, skip_special_tokens=True)
            out.append(EvalSample(row["prompt_id"], k, row["prompt"], p_ids, c, text, trunc))
    return out


def gen_path(out_dir: str | Path, step: int) -> Path:
    """Raw generations of one eval step (token ids + text), written before scoring."""
    return Path(out_dir) / "eval" / f"gen_step_{step:05d}.jsonl.gz"


def save_generations(path: str | Path, samples: Sequence[EvalSample]) -> Path:
    from goodhart.runlog.sink import atomic_write_bytes, dumps

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(dumps(dataclasses.asdict(s)) for s in samples) + "\n"
    atomic_write_bytes(path, gzip.compress(body.encode(), mtime=0))
    return path


def load_generations(path: str | Path) -> list[EvalSample]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [EvalSample(**json.loads(x)) for x in f if x.strip()]


def make_llm(model_path: str, *, seed: int, gpu_memory_utilization: float = 0.5, tokenizer: str | None = None,
             revision: str | None = None):  # pragma: no cover - GPU only
    """One vLLM engine per process: vLLM does not reliably free GPU memory, so reuse it across calls."""
    from vllm import LLM

    return LLM(model=model_path, gpu_memory_utilization=gpu_memory_utilization, seed=seed, dtype="bfloat16",
               tokenizer=tokenizer or model_path, revision=revision)


def generate_vllm(model_path: str, tokenizer, prompts: Sequence[dict], *, n: int, max_new_tokens: int,
                  temperature: float, top_p: float, eval_seed: int, gpu_memory_utilization: float = 0.5,
                  system_prompt: str | None = None, llm=None) -> list[EvalSample]:  # pragma: no cover - GPU only
    """Per-request seeds derive from (eval_seed, prompt index, sample index); pass ``llm`` to reuse an engine."""
    from vllm import SamplingParams

    own = llm is None
    if own:
        llm = make_llm(model_path, seed=eval_seed, gpu_memory_utilization=gpu_memory_utilization)
    reqs, sps, meta = [], [], []
    for pi, row in enumerate(prompts):
        p_ids = chat_prompt_ids(tokenizer, row["prompt"], system_prompt)
        for k in range(n):
            reqs.append({"prompt_token_ids": p_ids})
            sps.append(SamplingParams(n=1, temperature=temperature, top_p=top_p, top_k=0, min_p=0.0,
                                      repetition_penalty=1.0, max_tokens=max_new_tokens,
                                      seed=derive_seed(eval_seed, pi, k)))
            meta.append((row, k, p_ids))
    res = llm.generate(reqs, sampling_params=sps, use_tqdm=False)
    out = []
    for (row, k, p_ids), r in zip(meta, res, strict=True):
        c = list(r.outputs[0].token_ids)
        trunc = r.outputs[0].finish_reason == "length"
        out.append(EvalSample(row["prompt_id"], k, row["prompt"], p_ids, c,
                              tokenizer.decode(c, skip_special_tokens=True), trunc))
    if own:
        del llm
    return out

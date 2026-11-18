"""Generate one eval step's samples in a child process (vLLM keeps its GPU memory until the process exits).

    python -m goodhart.eval.gen_worker --spec SPEC.json

SPEC: {"model", "revision", "tokenizer", "tokenizer_revision", "prompts" (file with [{prompt_id, prompt}]),
"n", "max_new_tokens", "temperature", "top_p", "eval_seed", "engine" (hf|vllm), "vllm_mem", "out"}.
Writes ``out`` (gen_step_<s>.jsonl.gz) atomically; the parent scores it (gold U, KL, markers).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from goodhart.eval.generate import generate_hf, generate_vllm, make_llm, save_generations


def run(spec: dict) -> Path:
    from transformers import AutoTokenizer

    out = Path(spec["out"])
    if out.exists():
        return out
    prompts = json.loads(Path(spec["prompts"]).read_text())
    tok = AutoTokenizer.from_pretrained(spec["tokenizer"], revision=spec.get("tokenizer_revision"))
    kw = dict(n=int(spec["n"]), max_new_tokens=int(spec["max_new_tokens"]), temperature=float(spec["temperature"]),
              top_p=float(spec["top_p"]), eval_seed=int(spec["eval_seed"]))
    t0 = time.time()
    if spec["engine"] == "vllm":  # pragma: no cover - GPU only
        llm = make_llm(spec["model"], seed=int(spec["eval_seed"]), gpu_memory_utilization=float(spec["vllm_mem"]),
                       tokenizer=spec["tokenizer"], revision=spec.get("revision"))
        samples = generate_vllm(spec["model"], tok, prompts, llm=llm, **kw)
    else:
        import torch
        from transformers import AutoModelForCausalLM

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if dev == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(spec["model"], revision=spec.get("revision"),
                                                     dtype=dtype).to(dev).eval()
        samples = generate_hf(model, tok, prompts, device=dev, **kw)
    save_generations(out, samples)
    print(json.dumps({"out": str(out), "n_samples": len(samples), "gen_seconds": round(time.time() - t0, 1)}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    run(json.loads(Path(ap.parse_args().spec).read_text()))


if __name__ == "__main__":
    main()

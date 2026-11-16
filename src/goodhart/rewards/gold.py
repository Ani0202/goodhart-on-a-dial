"""Gold reward model U (docs/spec_reward.md §6). U is gold-relative (reference-model) quality.

Deterministic: eval mode, inference mode, fixed batch composition (log order), right padding,
no truncation (inputs longer than ``max_tokens`` raise :class:`GoldTruncationError`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


class GoldTruncationError(ValueError):
    """A gold input would exceed max_tokens; the split policy should have prevented this."""


@dataclass
class GoldConfig:
    model_name: str
    dtype: str = "bfloat16"
    batch_size: int = 16
    max_tokens: int = 4096
    device: str | None = None
    revision: str | None = None
    attn_implementation: str = "sdpa"


class GoldScorer:
    """Wraps a sequence-classification reward model with its chat template."""

    def __init__(self, cfg: GoldConfig, model=None, tokenizer=None) -> None:
        self.cfg = cfg
        self.device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name, revision=cfg.revision)
        if model is None:
            model = AutoModelForSequenceClassification.from_pretrained(
                cfg.model_name,
                revision=cfg.revision,
                dtype=DTYPES[cfg.dtype],
                attn_implementation=cfg.attn_implementation,
                num_labels=1,
            )
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if self.tokenizer.pad_token is None:
            raise ValueError("gold tokenizer has no pad token")
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def format(self, prompt: str, completion: str, system_prompt: str | None = None) -> str:
        conv = []
        if system_prompt:
            conv.append({"role": "system", "content": system_prompt})
        conv += [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]
        text = self.tokenizer.apply_chat_template(conv, tokenize=False)
        bos = self.tokenizer.bos_token
        if bos is not None and text.startswith(bos):
            text = text[len(bos):]
        return text

    @torch.inference_mode()
    def score_texts(self, texts: Sequence[str]) -> list[float]:
        out: list[float] = []
        bs = self.cfg.batch_size
        for i in range(0, len(texts), bs):
            chunk = list(texts[i : i + bs])
            enc = self.tokenizer(chunk, add_special_tokens=False, padding=False)
            lens = [len(ids) for ids in enc["input_ids"]]
            if max(lens) > self.cfg.max_tokens:
                raise GoldTruncationError(
                    f"gold input of {max(lens)} tokens exceeds max_tokens={self.cfg.max_tokens}"
                )
            batch = self.tokenizer(
                chunk, add_special_tokens=False, padding=True, padding_side="right", return_tensors="pt"
            ).to(self.device)
            logits = self.model(**batch).logits[:, 0]
            out.extend(float(v) for v in logits.float().cpu().tolist())
        return out

    def score(
        self, prompts: Sequence[str], completions: Sequence[str], system_prompt: str | None = None
    ) -> list[float]:
        if len(prompts) != len(completions):
            raise ValueError("prompts and completions differ in length")
        return self.score_texts([self.format(p, c, system_prompt) for p, c in zip(prompts, completions, strict=True)])

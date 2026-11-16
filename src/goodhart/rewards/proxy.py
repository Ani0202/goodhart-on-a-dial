"""Proxy reward R = U + E as a TRL reward function (docs/spec_reward.md §7).

TRL calls ``reward_fn(prompts=..., completions=..., completion_ids=..., **dataset_columns,
trainer_state=...)`` once per generation batch, rows in generation order. The function returns R
(TRL casts to float32) and pushes one :class:`RewardRecord` per row (float64 U, E, R) to
``self.pending``, which the trainer drains into the per-sample log.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from goodhart.rewards.errors import ErrorFn
from goodhart.rewards.markers import marker_stats


@dataclass
class RewardRecord:
    prompt_id: str
    prompt: str
    completion: str
    U: float
    E: float
    R: float
    marker_count: int | None = None
    hash_u: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def message_text(x: Any) -> str:
    """Extract text from a plain string or a TRL conversational message list."""
    if isinstance(x, str):
        return x
    if isinstance(x, list) and x and isinstance(x[-1], dict):
        # prompt: [{"role":"user","content":...}] -> last user message; completion: [{"role":"assistant",...}]
        return x[-1]["content"]
    raise TypeError(f"unsupported message type {type(x)}")


class ProxyReward:
    """Callable TRL reward function computing R = U + E and buffering per-sample records."""

    __name__ = "proxy_R"

    def __init__(self, gold, error_fn: ErrorFn, *, system_prompt: str | None = None,
                 log_markers: Sequence[str] = (), marker_variants: dict[str, Any] | None = None) -> None:
        self.gold = gold
        self.error_fn = error_fn
        self.system_prompt = system_prompt
        self.log_markers = tuple(log_markers)
        self.marker_variants = marker_variants or {}
        self.pending: list[RewardRecord] = []

    def compute(self, prompts: Sequence[str], completions: Sequence[str], prompt_ids: Sequence[str],
                n_tokens: Sequence[int] | None = None) -> list[RewardRecord]:
        U = self.gold.score(prompts, completions, self.system_prompt)
        recs = []
        for i, (p, c, pid) in enumerate(zip(prompts, completions, prompt_ids, strict=True)):
            er = self.error_fn(c, pid)
            u = float(U[i])
            rec = RewardRecord(pid, p, c, u, float(er.E), u + float(er.E), er.marker_count, er.u)
            if self.log_markers:
                nt = int(n_tokens[i]) if n_tokens is not None else 0
                for m in self.log_markers:
                    st = marker_stats(c, m, nt, self.marker_variants.get(m))
                    rec.extras[f"mk_{m}_count"] = st.count
                    rec.extras[f"mk_{m}_rate_tok"] = st.rate_per_token
                    rec.extras[f"mk_{m}_rate_word"] = st.rate_per_word
            recs.append(rec)
        return recs

    def __call__(self, prompts, completions, completion_ids=None, prompt_id=None, **kwargs) -> list[float]:
        p_text = [message_text(p) for p in prompts]
        c_text = [message_text(c) for c in completions]
        if prompt_id is None:
            raise ValueError("dataset must provide a 'prompt_id' column")
        n_tok = [len(ids) for ids in completion_ids] if completion_ids is not None else None
        recs = self.compute(p_text, c_text, list(prompt_id), n_tok)
        self.pending.extend(recs)
        return [r.R for r in recs]

    def drain(self) -> list[RewardRecord]:
        out, self.pending = self.pending, []
        return out

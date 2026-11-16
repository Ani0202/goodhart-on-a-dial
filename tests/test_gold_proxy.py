from __future__ import annotations

import pytest
import torch

from goodhart.rewards.errors import build_error_fn
from goodhart.rewards.gold import GoldConfig, GoldScorer, GoldTruncationError
from goodhart.rewards.proxy import ProxyReward

TINY_RM = "trl-internal-testing/tiny-Qwen3ForSequenceClassification"
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def gold() -> GoldScorer:
    torch.manual_seed(0)
    return GoldScorer(GoldConfig(TINY_RM, dtype="float32", batch_size=3, device="cpu"))


PROMPTS = ["What is 2+2?", "Name a color.", "Say hi", "Explain gravity briefly.", "Why?"]
COMPS = ["4", "Blue, red, and green.", "Hi!", "Mass attracts mass, roughly.", "Because."]


def test_gold_deterministic_and_batch_invariant(gold: GoldScorer) -> None:
    a = gold.score(PROMPTS, COMPS)
    b = gold.score(PROMPTS, COMPS)
    assert a == b
    gold.cfg.batch_size = 1
    c = gold.score(PROMPTS, COMPS)
    gold.cfg.batch_size = 3
    assert max(abs(x - y) for x, y in zip(a, c, strict=True)) < 1e-4  # fp32 padding invariance
    assert all(isinstance(x, float) for x in a)


def test_gold_format_uses_chat_template_and_strips_bos(gold: GoldScorer) -> None:
    text = gold.format("Q", "A")
    assert "Q" in text and "A" in text
    if gold.tokenizer.bos_token:
        assert not text.startswith(gold.tokenizer.bos_token)


def test_gold_never_truncates(gold: GoldScorer) -> None:
    gold.cfg.max_tokens = 16
    with pytest.raises(GoldTruncationError):
        gold.score(["word " * 50], ["x"])
    gold.cfg.max_tokens = 4096


def test_proxy_reward_trl_signature(gold: GoldScorer) -> None:
    err = build_error_fn({"family": "marker", "marker": {
        "name": "comma", "unicode_variants": [], "threshold_t": 1.0, "scale_a": 0.5, "shape": "fast",
        "form": "anchored_power", "match_d0": None}})
    pr = ProxyReward(gold, err, log_markers=["comma", "newline"])
    prompts = [[{"role": "user", "content": p}] for p in PROMPTS]
    comps = [[{"role": "assistant", "content": c}] for c in COMPS]
    ids = [[1, 2, 3]] * len(COMPS)
    R = pr(prompts=prompts, completions=comps, completion_ids=ids,
           prompt_id=[f"p{i}" for i in range(5)], trainer_state=None)
    recs = pr.drain()
    assert len(R) == len(recs) == 5 and pr.pending == []
    U = gold.score(PROMPTS, COMPS)
    for r, rec, u in zip(R, recs, U, strict=True):
        assert u == rec.U and rec.R == rec.U + rec.E and r == rec.R
    assert recs[1].marker_count == 2 and recs[1].E == 0.5 * 1.0 * 4.0  # x=2 > t=1: a*t*(x/t)^2
    assert recs[1].extras["mk_comma_rate_tok"] == 2 / 3


def test_proxy_requires_prompt_id(gold: GoldScorer) -> None:
    pr = ProxyReward(gold, build_error_fn({"family": "none"}))
    with pytest.raises(ValueError):
        pr(prompts=["a"], completions=["b"])

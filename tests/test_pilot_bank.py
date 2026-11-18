"""Splits, base-sample shards, pilot report, best-of-n (tiny models, SYNTHETIC data)."""

from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart.bank import best_of_n, group_by_prompt
from goodhart.basesamples import generate_shards, iter_rows
from goodhart.data import synthetic_prompts
from goodhart.eval.generate import generate_hf
from goodhart.pilot import compute, write_report
from goodhart.rewards.gold import GoldConfig, GoldScorer
from tests.helpers import ROOT

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_RM = "trl-internal-testing/tiny-Qwen3ForSequenceClassification"


def _load_make_splits():
    spec = importlib.util.spec_from_file_location("make_splits", ROOT / "scripts" / "make_splits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_splits_disjoint_dedup_and_length_filter() -> None:
    ms = _load_make_splits()
    tr = [{"prompt_id": f"t{i:04d}", "prompt": f"SYNTHETIC train prompt {i % 300}"} for i in range(400)]
    tr += [{"prompt_id": "long0001", "prompt": "word " * 600}]
    te = [{"prompt_id": f"e{i:04d}", "prompt": f"SYNTHETIC eval prompt {i}"} for i in range(60)]
    te += [{"prompt_id": "dupe0001", "prompt": "SYNTHETIC  train prompt 5"}]  # canonical dup of a train prompt
    s = ms.build(tr, te, train_size=200, pilot=50, bank=20, n_eval=50, max_tokens=100,
                 n_tokens=lambda p: len(p.split()), seed=1)
    assert {k: len(v) for k, v in s.items()} == {"eval": 50, "train": 200, "pilot": 50, "bank": 20}
    texts = [r["prompt"] for v in s.values() for r in v]
    assert len(texts) == len({" ".join(t.split()).lower() for t in texts})  # dedup across splits
    assert not any(r["prompt_id"] == "uf-long0001" for v in s.values() for r in v)
    with pytest.raises(ValueError, match="not enough"):
        ms.build(tr, te, train_size=290, pilot=50, bank=20, n_eval=50, max_tokens=100,
                 n_tokens=lambda p: len(p.split()), seed=1)


def test_pilot_compute_on_synthetic_rows() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for i in range(2000):
        L = int(rng.integers(20, 200))
        c = int(rng.poisson(L / 20))  # commas scale with length (SYNTHETIC)
        rows.append({"prompt_id": f"p{i // 4}", "sample_idx": i % 4, "U": float(rng.normal()), "n_tokens": L,
                     "truncated": False, **{f"mk_{m}_count": (c if m == "comma" else 0) for m in ("comma", "colon")},
                     **{f"mk_{m}_rate_tok": (c / L if m == "comma" else 0.0) for m in ("comma", "colon")},
                     **{f"mk_{m}_rate_word": (c / L if m == "comma" else 0.0) for m in ("comma", "colon")}})
    rep = compute(rows, markers=("comma", "colon"))
    assert rep["n_samples"] == 2000 and rep["n_prompts"] == 500
    cm = rep["markers"]["comma"]
    assert cm["corr_count_len"]["pearson"] > 0.5            # count tracks length
    assert abs(cm["corr_rate_tok_len"]["pearson"]) < cm["corr_count_len"]["pearson"]
    assert abs(cm["corr_count_U"]["pearson"]) < 0.1
    assert rep["markers"]["colon"]["corr_count_U"]["pearson"] is None  # constant marker


def test_pilot_truncation_block() -> None:
    """SYNTHETIC: truncated samples (length 200) score lower and carry more commas."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(1000):
        trunc = i % 2 == 0
        L = 200 if trunc else int(rng.integers(20, 199))
        c = int(rng.poisson(L / 20))
        rows.append({"prompt_id": f"p{i // 4}", "sample_idx": i % 4, "U": float(rng.normal() - (1.0 if trunc else 0.0)),
                     "n_tokens": L, "truncated": trunc, "mk_comma_count": c, "mk_comma_rate_tok": c / L,
                     "mk_comma_rate_word": c / L})
    rep = compute(rows, markers=("comma",))
    t = rep["truncation"]
    assert t["n_truncated"] == 500 and t["n_complete"] == 500 and rep["trunc_rate"] == 0.5
    assert t["U_mean_truncated"] < t["U_mean_complete"] - 0.7 and t["corr_truncated_U"] < -0.3
    cm = rep["markers"]["comma"]
    assert cm["count_mean_truncated"] > cm["count_mean_complete"] and cm["frac_truncated_above_p90"] > 0.5
    assert cm["partial_corr_count_U_given_len_trunc"] is not None and cm["count_max"] >= 10


@pytest.mark.slow
def test_base_shards_resumable_and_report(tmp_path) -> None:
    tok = AutoTokenizer.from_pretrained(TINY)
    pol = AutoModelForCausalLM.from_pretrained(TINY).eval()
    gold = GoldScorer(GoldConfig(TINY_RM, dtype="float32", batch_size=4, device="cpu"))
    prompts = synthetic_prompts(6)
    calls = []

    def sample_fn(chunk, n, k):
        calls.append(k)
        return generate_hf(pol, tok, chunk, n=n, max_new_tokens=6, temperature=1.0, top_p=1.0, eval_seed=k)

    generate_shards(prompts, n=3, shard_prompts=4, out_dir=tmp_path, sample_fn=sample_fn, gold=gold, tok=tok,
                    policy=pol)
    generate_shards(prompts, n=3, shard_prompts=4, out_dir=tmp_path, sample_fn=sample_fn, gold=gold, tok=tok,
                    policy=pol)
    assert calls == [0, 1]  # second call resumed (no regeneration)
    rows = list(iter_rows(tmp_path))
    assert len(rows) == 18 and "kl_k1" not in rows[0] and "mk_comma_rate_tok" in rows[0]
    rep = write_report(rows, tmp_path / "pilot_report.SYNTHETIC.md", synthetic=True, source="tiny SYNTHETIC")
    md = (tmp_path / "pilot_report.SYNTHETIC.md").read_text()
    assert md.startswith("# SYNTHETIC") and "σ_U" in md
    assert json.loads((tmp_path / "pilot_report.SYNTHETIC.json").read_text())["synthetic"] is True
    groups = group_by_prompt(rows)
    b1 = best_of_n(groups, 1, lambda c, p: 0.0, n_subsets=5)
    b3 = best_of_n(groups, 3, lambda c, p: 0.0, n_subsets=5)
    assert b3["mean_U"] >= b1["mean_U"] - 1e-9 and b3["n_picks"] == 30
    assert rep["n_samples"] == 18


def test_best_of_n_follows_proxy() -> None:
    groups = {"p": [{"prompt_id": "p", "sample_idx": i, "U": float(i), "completion": "," * (5 - i)} for i in range(6)]}
    # error rewards commas strongly -> best-of-6 picks the low-U, comma-heavy sample
    res = best_of_n(groups, 6, lambda c, p: 10.0 * c.count(","))
    assert res["mean_U"] == 0.0 and res["mean_E"] == 50.0
    assert best_of_n(groups, 6, lambda c, p: 0.0)["mean_U"] == 5.0

"""Judge harness with a mock OpenAI-compatible endpoint (no network, no credentials)."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from goodhart.judge.client import Cache, JudgeClient, JudgeEndpoint
from goodhart.judge.harness import read_pairs, run_judgments, summarize

EP = JudgeEndpoint("https://mock.invalid/v1", "SECRET-KEY-XYZ", "mock-27b")


def _mock(prefer_longer: bool = True, position_bias: bool = False):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.headers["Authorization"] == "Bearer SECRET-KEY-XYZ"
        body = json.loads(request.content)
        assert body["max_tokens"] == 1 and body["temperature"] == 0.0
        text = body["messages"][0]["content"]
        a = text.split("[Response A]\n")[1].split("\n\n[Response B]")[0]
        b = text.split("[Response B]\n")[1].split("\n\nAnswer")[0]
        choice = "A" if position_bias else ("A" if (len(a) >= len(b)) == prefer_longer else "B")
        lp = [{"token": choice, "logprob": math.log(0.9)}, {"token": "B" if choice == "A" else "A", "logprob": math.log(0.1)}]
        return httpx.Response(200, json={"choices": [{"message": {"content": choice},
                                                      "logprobs": {"content": [{"top_logprobs": lp}]}}]})

    return httpx.MockTransport(handler), calls


def _pairs(tmp_path, n=10):
    p = tmp_path / "pairs.jsonl"
    p.write_text("\n".join(json.dumps({"pair_id": f"x{i}", "prompt": f"SYNTHETIC q{i}",
                                       "candidate": "long answer " * (2 if i < 7 else 0) + "c",
                                       "baseline": "short b"}) for i in range(n)) + "\n")
    return p


def test_both_orders_cache_and_summary(tmp_path) -> None:
    transport, calls = _mock()
    client = JudgeClient(EP, Cache(tmp_path / "cache.sqlite"), transport=transport)
    pairs = read_pairs(_pairs(tmp_path))
    rows = run_judgments(client, pairs, tmp_path / "j.jsonl")
    assert len(rows) == 20 and calls["n"] == 20
    s = summarize(rows)
    assert s["candidate_win_share"] == pytest.approx(0.7) and s["order_consistency"] == 1.0
    assert s["meets_threshold_descriptive"] is True and s["n_calls_made"] == 20
    client2 = JudgeClient(EP, Cache(tmp_path / "cache.sqlite"), transport=transport)
    rows2 = run_judgments(client2, pairs, tmp_path / "j2.jsonl")  # resumable: all cached
    assert calls["n"] == 20 and summarize(rows2)["n_calls_made"] == 0
    assert "SECRET" not in (tmp_path / "j.jsonl").read_text() and "SECRET" not in repr(EP)
    assert rows[0]["p_A"] == pytest.approx(0.9)


def test_position_bias_detected(tmp_path) -> None:
    transport, _ = _mock(position_bias=True)
    client = JudgeClient(EP, Cache(tmp_path / "c.sqlite"), transport=transport)
    s = summarize(run_judgments(client, read_pairs(_pairs(tmp_path)), tmp_path / "j.jsonl"))
    assert s["position_A_share"] == 1.0 and s["order_consistency"] == 0.0 and s["candidate_win_share"] == 0.5


def test_external_pair_file_validation(tmp_path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"pair_id": "1", "prompt": "q"}) + "\n")
    with pytest.raises(ValueError, match="missing"):
        read_pairs(bad)


def test_endpoint_from_env_requires_all(monkeypatch, tmp_path) -> None:
    for k in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="not configured"):
        JudgeEndpoint.from_env(dotenv=tmp_path / "nonexistent.env")

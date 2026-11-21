"""Judge harness with a mock OpenAI-compatible endpoint (no network, no credentials)."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from goodhart.judge.client import Cache, JudgeClient, JudgeEndpoint
from goodhart.judge.harness import read_pairs, run_judgments, summarize
from tests.helpers import ROOT

EP = JudgeEndpoint("https://mock.invalid/v1", "SECRET-KEY-XYZ", "mock-27b")


def _mock(prefer_longer: bool = True, position_bias: bool = False):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        assert request.headers["Authorization"] == "Bearer SECRET-KEY-XYZ"
        body = json.loads(request.content)
        assert body["max_tokens"] == 1 and body["temperature"] == 0.0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}  # reasoning off (judge_probe 2026-11-20)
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


def test_judge_probe_reports_reasoning_and_never_the_key() -> None:
    """scripts/judge_probe.py against a mock reasoning endpoint: content empty when max_tokens=1 is spent on
    reasoning; the report records that, and the API key never appears in it."""
    import importlib.util
    import json as _json

    from goodhart.judge.client import JudgeEndpoint

    spec = importlib.util.spec_from_file_location("judge_probe", ROOT / "scripts" / "judge_probe.py")
    jp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jp)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        body = _json.loads(req.content)
        no_think = body.get("chat_template_kwargs", {}).get("enable_thinking") is False
        if no_think:
            msg = {"content": "A"}
            lp = {"content": [{"token": "A", "logprob": -0.01, "top_logprobs": [{"token": "A", "logprob": -0.01},
                                                                              {"token": "B", "logprob": -5.0}]}]}
        else:
            msg = {"content": "", "reasoning_content": "Let me think"}
            lp = None
        return httpx.Response(200, json={"choices": [{"message": msg, "finish_reason": "length", "logprobs": lp}],
                                         "usage": {"completion_tokens": 1}})

    ep = JudgeEndpoint("http://x/v1", "SECRET-KEY-123", "m")
    rep = jp.probe(ep, "m", transport=httpx.MockTransport(handler))
    assert "SECRET-KEY-123" not in _json.dumps(rep)
    assert rep["models"]["ids"] == ["m"]
    assert rep["variants"]["max1_default"]["content"] == "" and rep["variants"]["max1_default"]["reasoning_chars"] > 0
    ok = rep["variants"]["max1_no_think_kwarg"]
    assert ok["content"] == "A" and ok["logprobs_present"] and ok["p_A"] > 0.9


def test_disable_thinking_is_part_of_the_cache_key() -> None:
    c_on = JudgeClient(EP, Cache(":memory:"))
    c_off = JudgeClient(EP, Cache(":memory:"), disable_thinking=False)
    msgs = [{"role": "user", "content": "SYNTHETIC"}]
    b_on, b_off = c_on.request_body(msgs), c_off.request_body(msgs)
    assert "chat_template_kwargs" not in b_off
    assert JudgeClient.key(b_on, "v") != JudgeClient.key(b_off, "v")

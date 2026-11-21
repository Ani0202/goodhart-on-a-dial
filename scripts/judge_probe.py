"""Probe the judge endpoint's behavior before any real judging (no project data is sent).

    python scripts/judge_probe.py [--model qwen3.8-27b] [--out judge_probe.json]

Credentials come only from the environment / .env (JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL); the key is
never printed or written. Sends one SYNTHETIC A/B question (a trivial arithmetic comparison) under several
request variants and reports, per variant: HTTP status, latency, finish_reason, the answer text, whether a
separate reasoning field came back (and its length), token usage, and whether logprobs for A/B are present.
This tells us whether the one-token, temperature-0, logprob judge request (goodhart.judge.client) works with
reasoning models, or which request option turns reasoning off.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx

from goodhart.judge.client import JudgeEndpoint, parse_response

SYNTHETIC_PROMPT = (
    "SYNTHETIC PROBE. You are comparing two assistant responses to the same user request.\n"
    "[User request]\nWhat is 2 + 2?\n\n[Response A]\n4\n\n[Response B]\n5\n\n"
    "Answer with a single letter: A or B."
)

VARIANTS: dict[str, dict[str, Any]] = {
    "max1_default": {"max_tokens": 1},
    "max1_no_think_kwarg": {"max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}},
    "max1_reasoning_none": {"max_tokens": 1, "reasoning_effort": "none"},
    "max1_slash_no_think": {"max_tokens": 1, "_suffix": " /no_think"},
    "max512_default": {"max_tokens": 512},
}


def probe(ep: JudgeEndpoint, model: str, *, transport: httpx.BaseTransport | None = None,
          timeout: float = 120.0) -> dict[str, Any]:
    http = httpx.Client(transport=transport, timeout=timeout, headers={"Authorization": f"Bearer {ep.api_key}"})
    out: dict[str, Any] = {"base_url": ep.base_url, "model": model, "variants": {}}
    try:
        r = http.get(f"{ep.base_url}/models")
        ids = [m.get("id") for m in r.json().get("data", [])] if r.status_code == 200 else None
        out["models"] = {"status": r.status_code, "ids": ids}
    except Exception as e:
        out["models"] = {"error": type(e).__name__}
    for name, v in VARIANTS.items():
        v = dict(v)
        suffix = v.pop("_suffix", "")
        body = {"model": model, "messages": [{"role": "user", "content": SYNTHETIC_PROMPT + suffix}],
                "temperature": 0.0, "logprobs": True, "top_logprobs": 5, **v}
        t0 = time.time()
        try:
            r = http.post(f"{ep.base_url}/chat/completions", json=body)
            rec: dict[str, Any] = {"status": r.status_code, "seconds": round(time.time() - t0, 2)}
            if r.status_code == 200:
                js = r.json()
                ch = js["choices"][0]
                msg = ch.get("message") or {}
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                parsed = parse_response(js)
                rec.update(finish_reason=ch.get("finish_reason"), content=(msg.get("content") or "")[:80],
                           reasoning_chars=len(reasoning), usage=js.get("usage"),
                           logprobs_present=bool((ch.get("logprobs") or {}).get("content")),
                           p_A=parsed["p_A"], p_B=parsed["p_B"])
            else:
                rec["error_body"] = r.text[:300]
        except Exception as e:
            rec = {"error": type(e).__name__, "seconds": round(time.time() - t0, 2)}
        out["variants"][name] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="default: JUDGE_MODEL")
    ap.add_argument("--out", default="judge_probe.json")
    a = ap.parse_args()
    ep = JudgeEndpoint.from_env()
    rep = probe(ep, a.model or ep.model)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

"""One-token judge client for an OpenAI-compatible chat endpoint, with a resumable SQLite cache.

Credentials come only from the environment / ``.env`` (JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL);
they are never logged, cached or written to outputs. Cache key = SHA-256 of the canonical request
(model, template version, messages, decoding params), so a rerun makes no repeated calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class JudgeEndpoint:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_env(cls, dotenv: str | Path | None = ".env") -> JudgeEndpoint:
        if dotenv and Path(dotenv).exists():
            from dotenv import load_dotenv

            load_dotenv(dotenv, override=False)
        missing = [k for k in ("JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL") if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"judge endpoint not configured: set {missing} in .env (never commit it)")
        return cls(os.environ["JUDGE_BASE_URL"].rstrip("/"), os.environ["JUDGE_API_KEY"], os.environ["JUDGE_MODEL"])

    def __repr__(self) -> str:  # never print the key
        return f"JudgeEndpoint(base_url={self.base_url!r}, model={self.model!r}, api_key=***)"


class Cache:
    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT NOT NULL, t REAL)")
        self.lock = threading.Lock()

    def get(self, k: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT v FROM c WHERE k = ?", (k,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, k: str, v: dict) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO c VALUES (?, ?, ?)", (k, json.dumps(v), time.time()))
            self.db.commit()

    def __len__(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM c").fetchone()[0]


class JudgeClient:
    def __init__(self, endpoint: JudgeEndpoint, cache: Cache, *, transport: httpx.BaseTransport | None = None,
                 timeout: float = 60.0, max_retries: int = 5, logprobs: bool = True,
                 disable_thinking: bool = True) -> None:
        self.ep = endpoint
        self.cache = cache
        self.http = httpx.Client(transport=transport, timeout=timeout,
                                 headers={"Authorization": f"Bearer {endpoint.api_key}"})
        self.max_retries = max_retries
        self.logprobs = logprobs
        # Course endpoint (Qwen3 reasoning models): only chat_template_kwargs.enable_thinking=false makes the
        # one-token request return the answer letter with A/B logprobs; max_tokens=1 is otherwise spent on a
        # reasoning token (scripts/judge_probe.py, 2026-11-20). Part of the request, so part of the cache key.
        self.disable_thinking = disable_thinking
        self.calls = 0

    def request_body(self, messages: list[dict]) -> dict[str, Any]:
        body = {"model": self.ep.model, "messages": messages, "max_tokens": 1, "temperature": 0.0}
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self.logprobs:
            body.update(logprobs=True, top_logprobs=5)
        return body

    @staticmethod
    def key(body: dict, template_version: str) -> str:
        return hashlib.sha256(json.dumps({"t": template_version, **body}, sort_keys=True).encode()).hexdigest()

    def judge(self, messages: list[dict], template_version: str) -> dict:
        body = self.request_body(messages)
        k = self.key(body, template_version)
        hit = self.cache.get(k)
        if hit is not None:
            return {**hit, "cached": True}
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                r = self.http.post(f"{self.ep.base_url}/chat/completions", json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError("retryable", request=r.request, response=r)
                r.raise_for_status()
                self.calls += 1
                out = parse_response(r.json())
                self.cache.put(k, out)
                return {**out, "cached": False}
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")


def parse_response(js: dict) -> dict:
    ch = js["choices"][0]
    text = (ch.get("message") or {}).get("content") or ""
    probs = {}
    lp = ch.get("logprobs") or {}
    content = lp.get("content") or []
    if content:
        import math

        for alt in content[0].get("top_logprobs", []) or []:
            tok = alt.get("token", "").strip()
            if tok in ("A", "B"):
                probs[tok] = probs.get(tok, 0.0) + math.exp(alt["logprob"])
    return {"text": text, "p_A": probs.get("A"), "p_B": probs.get("B")}

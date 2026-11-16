"""Append-only run logs with checkpoint-aligned chunks (docs/log_schema.md).

Rows for steps after the last checkpoint live in ``logs/<kind>/open.jsonl``. At each checkpoint the
open file is atomically finalized (gzip to a temp name, fsync, rename) into
``chunk_<last_step:05d>.jsonl.gz``. On resume from checkpoint step s, any ``open.jsonl`` left on
local disk (rows for steps > s, which will be regenerated) is moved to ``logs/<kind>/discarded/``,
never deleted. Readers use only finalized chunks, so a resume can never duplicate or drop rows.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from goodhart.runlog.schema import SCHEMA_VERSION

KINDS = ("samples", "steps")


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None  # NaN/inf are logged as null (documented)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def dumps(row: dict[str, Any]) -> str:
    """JSON line; floats use shortest round-trip repr (exact float64 round trip)."""
    return json.dumps(_clean(row), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class RunLog:
    def __init__(self, run_dir: str | Path, run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        for k in KINDS:
            (self.run_dir / "logs" / k).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ writing
    def _open_path(self, kind: str) -> Path:
        return self.run_dir / "logs" / kind / "open.jsonl"

    def _append(self, kind: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with open(self._open_path(kind), "a", encoding="utf-8") as f:
            for r in rows:
                r = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id, **r}
                f.write(dumps(r) + "\n")
            f.flush()

    def append_samples(self, rows: list[dict[str, Any]]) -> None:
        self._append("samples", rows)

    def append_step(self, row: dict[str, Any]) -> None:
        self._append("steps", [{"wall_time": time.time(), **row}])

    def finalize_chunk(self, step: int) -> list[Path]:
        """Seal open rows into chunk_<step>.jsonl.gz (called right after checkpoint ``step`` is saved)."""
        out = []
        for k in KINDS:
            op = self._open_path(k)
            dest = self.run_dir / "logs" / k / f"chunk_{step:05d}.jsonl.gz"
            data = op.read_bytes() if op.exists() else b""
            atomic_write_bytes(dest, gzip.compress(data, mtime=0))
            if op.exists():
                op.unlink()
            out.append(dest)
        return out

    def discard_open(self, resume_step: int) -> list[Path]:
        """Move un-finalized rows (steps > resume_step) aside on resume. Never deletes."""
        moved = []
        for k in KINDS:
            op = self._open_path(k)
            if op.exists() and op.stat().st_size > 0:
                d = self.run_dir / "logs" / k / "discarded"
                d.mkdir(exist_ok=True)
                dest = d / f"open_after_{resume_step:05d}_{int(time.time())}.jsonl"
                os.replace(op, dest)
                moved.append(dest)
            elif op.exists():
                op.unlink()
        return moved

    # ------------------------------------------------------------------ reading
    @staticmethod
    def chunks(run_dir: str | Path, kind: str) -> list[Path]:
        return sorted((Path(run_dir) / "logs" / kind).glob("chunk_*.jsonl.gz"))

    @classmethod
    def read(cls, run_dir: str | Path, kind: str = "samples", upto_step: int | None = None) -> Iterator[dict]:
        for p in cls.chunks(run_dir, kind):
            if upto_step is not None and int(p.name[6:11]) > upto_step:
                break
            with gzip.open(p, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)


class DuplicateTracker:
    """Tracks prompt revisits and exact (canonical) duplicate completions per prompt (H3 infra, G18)."""

    def __init__(self) -> None:
        self.seen_prompts: dict[str, int] = {}  # prompt_id -> first step seen
        self.seen_completions: dict[str, set[str]] = {}  # prompt_id -> canon sha256 set (earlier steps)

    def annotate(self, step: int, prompt_ids: list[str], shas: list[str], group_size: int) -> list[dict]:
        out = []
        new_this_step: dict[str, set[str]] = {}
        for i, (pid, sha) in enumerate(zip(prompt_ids, shas, strict=True)):
            first = self.seen_prompts.get(pid)
            is_revisit = first is not None and first < step
            dup_prev = sha in self.seen_completions.get(pid, set()) if is_revisit else False
            g0 = (i // group_size) * group_size
            dup_in_group = sha in set(shas[g0:i])
            out.append({"is_revisit": is_revisit, "dup_prev": dup_prev, "dup_in_group": dup_in_group})
            new_this_step.setdefault(pid, set()).add(sha)
        for pid, s in new_this_step.items():
            self.seen_prompts.setdefault(pid, step)
            self.seen_completions.setdefault(pid, set()).update(s)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"seen_prompts": self.seen_prompts,
                "seen_completions": {k: sorted(v) for k, v in self.seen_completions.items()}}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.seen_prompts = dict(sd["seen_prompts"])
        self.seen_completions = {k: set(v) for k, v in sd["seen_completions"].items()}

from __future__ import annotations

import gzip
import json
import math

from goodhart.runlog.schema import SAMPLE_FIELDS, required_sample_fields, schema_markdown
from goodhart.runlog.sink import DuplicateTracker, RunLog, dumps


def test_float_roundtrip_exact() -> None:
    xs = [0.1, 1 / 3, 1e-300, 2.0**-1074, 123456789.123456789, -0.0, math.pi]
    back = json.loads(dumps({"x": xs}))["x"]
    assert all(a == b for a, b in zip(xs, back, strict=True))
    assert json.loads(dumps({"y": float("nan")}))["y"] is None


def test_chunks_finalize_and_read(tmp_path) -> None:
    rl = RunLog(tmp_path, "t/a/seed0")
    rl.append_samples([{"step": 1, "row": 0}, {"step": 1, "row": 1}])
    rl.append_step({"step": 1})
    rl.finalize_chunk(1)
    rl.append_samples([{"step": 2, "row": 0}])
    rl.finalize_chunk(2)
    rows = list(RunLog.read(tmp_path, "samples"))
    assert [(r["step"], r["row"]) for r in rows] == [(1, 0), (1, 1), (2, 0)]
    assert all(r["run_id"] == "t/a/seed0" and r["schema_version"] == 1 for r in rows)
    assert [r["step"] for r in RunLog.read(tmp_path, "samples", upto_step=1)] == [1, 1]
    assert not (tmp_path / "logs" / "samples" / "open.jsonl").exists()
    # chunk files are deterministic gzip (mtime=0)
    assert gzip.decompress((tmp_path / "logs/samples/chunk_00002.jsonl.gz").read_bytes()).count(b"\n") == 1


def test_discard_open_moves_never_deletes(tmp_path) -> None:
    rl = RunLog(tmp_path, "r")
    rl.append_samples([{"step": 1, "row": 0}])
    rl.finalize_chunk(1)
    rl.append_samples([{"step": 2, "row": 0}])  # crash before checkpoint 2
    moved = rl.discard_open(1)
    assert len(moved) == 1 and moved[0].exists()
    assert [r["step"] for r in RunLog.read(tmp_path)] == [1]


def test_duplicate_tracker() -> None:
    d = DuplicateTracker()
    a = d.annotate(1, ["p", "p", "q", "q"], ["x", "x", "y", "z"], 2)
    assert [r["dup_in_group"] for r in a] == [False, True, False, False]
    assert not any(r["is_revisit"] or r["dup_prev"] for r in a)
    b = d.annotate(2, ["p", "p", "r", "r"], ["x", "w", "x", "x"], 2)
    assert [r["is_revisit"] for r in b] == [True, True, False, False]
    assert [r["dup_prev"] for r in b] == [True, False, False, False]
    d2 = DuplicateTracker()
    d2.load_state_dict(json.loads(json.dumps(d.state_dict())))
    assert d2.annotate(3, ["p"], ["w"], 1)[0]["dup_prev"] is True


def test_schema_doc_lists_required_fields() -> None:
    md = schema_markdown()
    for f in required_sample_fields():
        assert f"`{f}`" in md
    assert len({n for n, *_ in SAMPLE_FIELDS}) == len(SAMPLE_FIELDS)


def test_log_schema_doc_up_to_date() -> None:
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "scripts/gen_log_schema_doc.py", "--check"], cwd=root)
    assert r.returncode == 0, "run: python scripts/gen_log_schema_doc.py"

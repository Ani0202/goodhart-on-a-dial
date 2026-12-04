"""Part H training diagnostics on a SYNTHETIC run directory."""

import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from goodhart.runlog.sink import RunLog

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("training_diagnostics", ROOT / "scripts" / "training_diagnostics.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _synthetic_run(d: Path) -> None:
    log = RunLog(d, "SYNTHETIC")
    for s in range(1, 61):
        log.append_samples([{"step": s, "prompt_id": f"p{s}", "gen_idx": g, "E": float(g if s > 35 else 0),
                             "U": float(g % 2)} for g in range(4)])
        log.append_step({"step": s, "trl": {"grad_norm": 30.0 if s % 10 == 0 else 5.0},
                         "grad_norm_ratio": float(s) if s % 25 == 1 else None})
        if s == 30:
            log.finalize_chunk(30)
    # a resumed step 60 logged twice: the last row wins
    log.append_step({"step": 60, "trl": {"grad_norm": 1.0}})
    log.finalize_chunk(60)


def test_diagnostics_synthetic(tmp_path):
    m = _mod()
    d = tmp_path / "tier1" / "marker_fast_rloo" / "seed0"
    _synthetic_run(d)
    out = m.run_diagnostics(d, clip=24.0)
    assert out["n_steps"] == 60
    assert out["clip_share"] == pytest.approx(5 / 60)  # steps 10..50 bind; step 60 replaced by its last row
    assert (out["pg_kl_ratio_first"], out["pg_kl_ratio_median"], out["pg_kl_ratio_last"]) == (1.0, 26.0, 51.0)
    assert out["sd_E_first25"] == 0.0
    assert out["sd_E_last25"] == pytest.approx(1.118033988749895)  # pstdev of 0..3
    assert out["sd_U_first25"] == pytest.approx(0.5)


def test_complete_only_delta_u(tmp_path):
    m = _mod()
    d = tmp_path / "tier1" / "gold_only_rloo" / "seed0"
    _synthetic_run(d)
    rows = [{"U": 3.0, "truncated": False}, {"U": 100.0, "truncated": True}, {"U": 5.0, "truncated": False}]
    (d / "eval").mkdir()
    with gzip.open(d / "eval" / "samples_step_00300.jsonl.gz", "wt") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    out = m.run_diagnostics(d, clip=24.0, samples=False, base_complete=[1.0, 3.0], sigma_u=2.0)
    assert out["complete_share_final"] == pytest.approx(2 / 3)
    assert out["dU_complete_final"] == pytest.approx((4.0 - 2.0) / 2.0)

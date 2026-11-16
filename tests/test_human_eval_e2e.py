"""Human-eval export blinding, and the end-to-end CPU smoke test:
reward -> train -> checkpoint -> resume -> eval -> KL* read (tiny models, 3 steps, SYNTHETIC)."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from transformers import TrainerCallback

from goodhart.eval.kl_read import KLReadOptions
from goodhart.eval.pipeline import read_curve
from goodhart.eval.run_eval import evaluate_run
from goodhart.eval.tables import build_reads
from goodhart.human_eval import export
from goodhart.runlog.sink import RunLog
from goodhart.train import trainer as trainer_mod
from goodhart.train.run import train
from tests.helpers import smoke_cfg


def test_human_eval_export_blinds_and_commits(tmp_path) -> None:
    pairs = [{"pair_id": f"tier1/marker_fast_rloo/seed0|p{i}|0", "prompt": f"SYNTHETIC q{i}",
              "candidate": f"cand {i}", "baseline": f"base {i}", "meta": {"arm": "marker_fast_rloo"}} for i in range(20)]
    paths = export(pairs, tmp_path)
    sheet = paths["items"].read_text()
    assert "marker_fast_rloo" not in sheet and "seed0" not in sheet and "tier1" not in sheet
    key = json.loads(paths["key"].read_text())
    assert len(key) == 20 and 3 <= sum(v["left_is_candidate"] for v in key.values()) <= 17
    assert paths["commitment"].read_text().split()[0] == hashlib.sha256(paths["key"].read_bytes()).hexdigest()
    with open(paths["items"]) as f:
        rows = list(csv.DictReader(f))
    order = [key[r["item_id"]]["pair_id"] for r in rows]
    assert order != [p["pair_id"] for p in pairs]  # shuffled
    assert export(pairs, tmp_path / "again")["key"].read_bytes() == paths["key"].read_bytes()  # seeded


class _Crash(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 2:
            raise KeyboardInterrupt("simulated disconnect")


@pytest.mark.slow
def test_end_to_end_smoke(tmp_path, monkeypatch) -> None:
    """reward -> train -> checkpoint -> (crash) resume -> eval -> KL* read, all on CPU."""
    gold_cfg = smoke_cfg(run={"arm": "gold_only_rloo"}, error={"family": "none"})
    marker_cfg = smoke_cfg()  # marker_fast_rloo with SMOKE constants
    train(gold_cfg, tmp_path / "gold")
    orig = trainer_mod.DialGRPOTrainer.__init__

    def crashing(self, *a, **k):
        orig(self, *a, **k)
        self.add_callback(_Crash())

    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", crashing)
    with pytest.raises(KeyboardInterrupt):
        train(marker_cfg, tmp_path / "fast")
    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", orig)
    train(marker_cfg, tmp_path / "fast")  # resume from checkpoint-1
    rows = list(RunLog.read(tmp_path / "fast"))
    assert sorted({r["step"] for r in rows}) == [1, 2, 3] and len(rows) == 24
    assert all(r["R"] == r["U"] + r["E"] for r in rows)
    assert all(r["marker_count"] is not None and r["above_t"] == (r["marker_count"] > 1) for r in rows)
    for name, cfg in (("gold", gold_cfg), ("fast", marker_cfg)):
        evaluate_run(tmp_path / name, tmp_path / "base", cfg=cfg)
    curves = {n: read_curve(tmp_path / n) for n in ("gold", "fast")}
    runs = {"gold": {"tier": "tier1", "arm": "gold_only_rloo", "adv_mode": "none", "seed": 0},
            "fast": {"tier": "tier1", "arm": "marker_fast_rloo", "adv_mode": "none", "seed": 0}}
    for crossing in ("first", "last"):
        reads, kstars = build_reads(runs, curves, ["gold"], opts=KLReadOptions(crossing=crossing))
        prim = [r for r in reads if r["value_column"] == "dU_sigma" and r["read_point"] == "KL*"]
        assert len(prim) == 2 and kstars["all"] > 0
        assert all(r["status"] in ("ok", "non_reaching", "outside_common_support") for r in prim)
        assert all(r["value"] is None for r in prim if r["status"] == "non_reaching")

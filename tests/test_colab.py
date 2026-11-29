"""Colab layer on CPU with a fake Drive directory (tiny models, SYNTHETIC prompts)."""

from __future__ import annotations

import csv
import json
import shutil
import zipfile
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from transformers import TrainerCallback

from goodhart.colab import bootstrap
from goodhart.colab.ckpt_sync import COMPLETE, DriveSync, atomic_write_json, verify_dir
from goodhart.colab.cost import summarize
from goodhart.colab.registry import assignment_for, load_registry, runs_for_account
from goodhart.colab.storage import estimate
from goodhart.runlog.sink import RunLog
from goodhart.train import trainer as trainer_mod
from tests.helpers import ROOT

SMOKE_OVER = {
    "models": {"policy": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
               "reference": "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
               "gold": "trl-internal-testing/tiny-Qwen3ForSequenceClassification",
               "gold_dtype": "float32", "gold_batch_size": 4},
    "data": {"dataset": "synthetic", "dataset_revision": "synthetic", "splits_file": "synthetic",
             "max_prompt_tokens": 64},
    "training": {"prompts_per_step": 2, "num_generations": 4, "max_steps": 3, "max_completion_length": 8,
                 "bf16_autocast": False, "save_steps": 1, "loss_type": "dr_grpo", "learning_rate": 1e-3,
                 "lr_scheduler_type": "constant", "warmup_steps": 0, "weight_decay": 0.0, "max_grad_norm": 1.0,
                 "temperature": 1.0, "mask_truncated_completions": False, "per_device_train_batch_size": 8,
                 "gradient_checkpointing": False, "optim": "adamw_torch"},
    "advantage": {"loo_correction": True},
    "kl": {"use_bias_correction_kl": True},
    "vllm": {"use_vllm": False},
    "logging": {"grad_norm_split_every": 0},
}


def _run(tmp: Path, **kw):
    return bootstrap.run("gold_only_rloo", 0, "aniket", status="smoke", local_root=tmp / "content",
                         drive_root=tmp / "drive" / "runs", overrides=kw.pop("overrides", SMOKE_OVER),
                         check_env=False, fetch_models=False, **kw)


# ------------------------------------------------------------------ pure pieces
def test_registry_no_duplicates_and_lookup() -> None:
    reg = load_registry(ROOT / "configs" / "registry.yaml")
    tier1 = [a for a in reg if a.tier == "tier1"]
    assert len(tier1) == 29  # proposal: Tier 1 = 29 runs
    assert assignment_for(ROOT / "configs" / "registry.yaml", "marker_fast_grpo", 4).account in ("aniket", "siddharth")
    assert len(runs_for_account(ROOT / "configs/registry.yaml", "aniket")) + len(
        runs_for_account(ROOT / "configs/registry.yaml", "siddharth")) == len(reg)


def test_registry_rejects_duplicates(tmp_path) -> None:
    p = tmp_path / "r.yaml"
    p.write_text("accounts: [a, b]\nruns:\n  - {tier: t, arm: x, seeds: [0, 0], account: [a, b]}\n")
    with pytest.raises(ValueError, match="duplicated"):
        load_registry(p)


def test_storage_estimate_matches_proposal_scale() -> None:
    e = estimate()
    assert 0.9 < e.snapshot_gb < 1.1 and 5.5 < e.full_ckpt_gb < 6.5
    assert 0.6 < e.total_stored_tb < 0.9          # user's expectation: ~0.75 TB for all tiers
    assert e.max_runs_per_day_per_account >= 8    # under the ~750 GB/day upload cap


def test_partial_and_corrupt_checkpoints_never_used(tmp_path) -> None:
    drive = tmp_path / "drive"
    s = DriveSync(tmp_path / "local", drive)
    good = drive / "ckpt" / "checkpoint-5"
    good.mkdir(parents=True)
    (good / "a.bin").write_bytes(b"x" * 10)
    atomic_write_json(good / COMPLETE, {"files": {"a.bin": {"sha256": "0", "size": 10}}})
    (drive / "ckpt" / ".checkpoint-9.partial").mkdir()
    (drive / "ckpt" / "checkpoint-7").mkdir()  # no COMPLETE.json
    assert s.latest_complete() == good
    assert not verify_dir(good, deep=True)      # wrong hash is caught by deep verification
    (good / "a.bin").write_bytes(b"x" * 9)      # truncated file
    with pytest.raises(RuntimeError, match="none verifies"):
        s.restore_latest()


# ------------------------------------------------------------------ end-to-end with fake Drive
@pytest.mark.slow
def test_bootstrap_run_layout_bundle_ledger(tmp_path) -> None:
    res = _run(tmp_path)
    drive = Path(res["drive"])
    assert [p.name for p in sorted((drive / "snapshots").glob("step_*"))] == ["step_00001", "step_00002", "step_00003"]
    assert all(verify_dir(p, deep=True) for p in (drive / "snapshots").glob("step_*"))
    assert verify_dir(drive / "ckpt_final" / "checkpoint-3", deep=True)
    assert not list((drive / "ckpt").glob("checkpoint-*"))  # latest moved to final
    m = json.loads((drive / "manifest.json").read_text())
    assert set(m["snapshots"]) == {"1", "2", "3"} and all(v["bytes"] > 0 for v in m["snapshots"].values())
    assert len(list((drive / "logs" / "samples").glob("chunk_*.jsonl.gz"))) == 3
    names = zipfile.ZipFile(res["bundle"]).namelist()
    assert {"resolved_config.yaml", "versions.json", "env.json", "manifest.json", "session.json"} <= set(names)
    assert drive.relative_to(tmp_path / "drive" / "runs").as_posix() == "_smoke/tier1/gold_only_rloo/seed0"
    ledger = tmp_path / "drive" / "costs" / "ledger_aniket.csv"
    with open(ledger) as f:
        rows = list(csv.DictReader(f))
    assert rows[-1]["run_id"] == "_smoke/tier1/gold_only_rloo/seed0" and rows[-1]["steps_done"] == "3"
    assert summarize(ledger)["n_runs"] == 1


class _Crash(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 2:
            raise KeyboardInterrupt("simulated Colab disconnect")


@pytest.mark.slow
def test_disconnect_resume_from_drive_is_exact(tmp_path, monkeypatch) -> None:
    a = _run(tmp_path / "A")
    orig = trainer_mod.DialGRPOTrainer.__init__

    def crashing(self, *args, **kw):
        orig(self, *args, **kw)
        self.add_callback(_Crash())

    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", crashing)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "B")
    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", orig)
    shutil.rmtree(tmp_path / "B" / "content")  # new Colab VM: local disk is gone
    b = _run(tmp_path / "B")
    assert b["resumed_from"] and b["resumed_from"].endswith("checkpoint-1")
    wa = load_file(Path(a["drive"]) / "ckpt_final/checkpoint-3/model.safetensors")
    wb = load_file(Path(b["drive"]) / "ckpt_final/checkpoint-3/model.safetensors")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    ra = [(r["step"], r["completion"], r["R"]) for r in RunLog.read(a["local"])]
    rb = [(r["step"], r["completion"], r["R"]) for r in RunLog.read(b["local"])]
    assert ra == rb and len(ra) == 3 * 8
    ledger = tmp_path / "B" / "drive" / "costs" / "ledger_aniket.csv"
    with open(ledger) as f:
        assert [r["steps_done"] for r in csv.DictReader(f)] == ["1", "2"]


def _sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.mark.slow
def test_rerun_of_finished_run_does_not_retrain(tmp_path) -> None:
    """Smoke 2026-11-17: a re-run after finishing restarted from scratch and overwrote ckpt_final."""
    a = _run(tmp_path)
    final = Path(a["final_ckpt"]) / "model.safetensors"
    before = (_sha(final), final.stat().st_mtime_ns)
    shutil.rmtree(tmp_path / "content")  # new Colab VM
    b = _run(tmp_path)
    assert b["already_complete"] and b["ledger_row"] is None and b["final_ckpt"] == a["final_ckpt"]
    assert (_sha(final), final.stat().st_mtime_ns) == before
    with open(tmp_path / "drive" / "costs" / "ledger_aniket.csv") as f:
        assert [r["steps_done"] for r in csv.DictReader(f)] == ["3"]


def _tied_policy(tmp: Path) -> dict:
    """Tiny policy with tie_word_embeddings=True, like Qwen2.5-0.5B (the checkpoint omits lm_head.weight)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    name = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    c = AutoConfig.from_pretrained(name)
    c.tie_word_embeddings = True
    torch.manual_seed(0)
    d = tmp / "tied_policy"
    AutoModelForCausalLM.from_config(c).save_pretrained(d)
    AutoTokenizer.from_pretrained(name).save_pretrained(d)
    return {"models": {**SMOKE_OVER["models"], "policy": str(d), "reference": str(d)}}


@pytest.mark.slow
@pytest.mark.parametrize("tied", [False, True])
def test_stop_after_then_resume_matches_uninterrupted(tmp_path, tied) -> None:
    """GPU smoke 2026-11-17 logged 'missing keys: lm_head.weight' on resume (tied Qwen2.5): must be harmless."""
    over = {**SMOKE_OVER, **_tied_policy(tmp_path)} if tied else SMOKE_OVER
    a = _run(tmp_path / "A", overrides=over)
    s = _run(tmp_path / "B", stop_after=2, overrides=over)
    assert s["final_ckpt"] is None and not s["already_complete"] and s["ledger_row"]["steps_done"] == 2
    assert verify_dir(Path(s["drive"]) / "ckpt" / "checkpoint-2")
    shutil.rmtree(tmp_path / "B" / "content")  # new Colab VM: local disk is gone
    b = _run(tmp_path / "B", overrides=over)
    assert b["resumed_from"].endswith("checkpoint-2") and b["final_ckpt"].endswith("ckpt_final/checkpoint-3")
    wa = load_file(Path(a["final_ckpt"]) / "model.safetensors")
    wb = load_file(Path(b["final_ckpt"]) / "model.safetensors")
    assert set(wa) == set(wb) and ("lm_head.weight" in wa) is (not tied)
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    if tied:  # the resumed weights changed from the initial ones, and the snapshot reloads with a tied head
        from transformers import AutoModelForCausalLM

        w0 = load_file(tmp_path / "tied_policy" / "model.safetensors")
        assert not torch.equal(w0["model.embed_tokens.weight"], wb["model.embed_tokens.weight"])
        m = AutoModelForCausalLM.from_pretrained(Path(b["drive"]) / "snapshots" / "step_00003")
        assert torch.equal(m.lm_head.weight, m.model.embed_tokens.weight)
    with open(tmp_path / "B" / "drive" / "costs" / "ledger_aniket.csv") as f:
        assert [r["steps_done"] for r in csv.DictReader(f)] == ["2", "1"]


def test_stop_after_rejected_for_main(tmp_path) -> None:
    with pytest.raises(ValueError, match="stop_after"):
        bootstrap.run("gold_only_rloo", 0, "aniket", status="main", stop_after=1, local_root=tmp_path,
                      drive_root=tmp_path, check_env=False, fetch_models=False)


def test_run_dirs_by_status_and_identity_guard(tmp_path) -> None:
    cfg = bootstrap.resolve_run_config("gold_only_rloo", 0, status="smoke", overrides=SMOKE_OVER)
    assert bootstrap.run_relpath(cfg).as_posix() == "_smoke/tier1/gold_only_rloo/seed0"
    assert bootstrap.base_relpath(cfg).as_posix() == "_smoke/base"
    main = bootstrap.resolve_run_config("gold_only_rloo", 0, status="main", prereg_sha="x")
    assert bootstrap.run_relpath(main).as_posix() == "tier1/gold_only_rloo/seed0"
    assert bootstrap.base_relpath(main).as_posix() == "base"
    d = tmp_path / "run"
    bootstrap.claim_run_dir(d, cfg, 3)
    bootstrap.claim_run_dir(d, cfg, 3)  # same identity: fine (resume)
    with pytest.raises(RuntimeError, match="different run"):
        bootstrap.claim_run_dir(d, cfg, 300)
    other = bootstrap.resolve_run_config("gold_only_rloo", 0, status="smoke",
                                         overrides={**SMOKE_OVER, "training": {**SMOKE_OVER["training"],
                                                                               "learning_rate": 2e-3}})
    with pytest.raises(RuntimeError, match="different run"):
        bootstrap.claim_run_dir(d, other, 3)
    legacy = tmp_path / "legacy"
    (legacy / "snapshots").mkdir(parents=True)
    with pytest.raises(RuntimeError, match=r"no run_identity\.json"):
        bootstrap.claim_run_dir(legacy, cfg, 3)


def test_gpu_free_guard() -> None:
    gib = 2**30
    assert bootstrap.check_gpu_free(mem_get_info=lambda: (21.5 * gib, 22.03 * gib))["gpu_free_gib_at_start"] == 21.5
    with pytest.raises(RuntimeError, match="Disconnect and delete runtime"):
        bootstrap.check_gpu_free(mem_get_info=lambda: (1.67 * gib, 22.03 * gib))


def test_bf16_snapshot_stores_tied_weights_once(tmp_path) -> None:
    """Smoke 2026-11-17: snapshots were 1.27 GB because the tied lm_head was saved as a second matrix."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from goodhart.train.callbacks import save_bf16_snapshot

    name = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    for tie in (True, False):
        c = AutoConfig.from_pretrained(name)
        c.tie_word_embeddings = tie
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_config(c)
        d = save_bf16_snapshot(m, None, tmp_path / f"snap_{tie}")
        assert ("lm_head.weight" in load_file(d / "model.safetensors")) is (not tie)
        m2 = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32)
        ref = m.state_dict()
        assert all(torch.equal(ref[k].to(torch.bfloat16).float(), v) for k, v in m2.state_dict().items())


def test_main_status_requires_registry_assignment(tmp_path) -> None:
    with pytest.raises(PermissionError):
        bootstrap.run("marker_fast_grpo", 1, "nobody", status="main", local_root=tmp_path, drive_root=tmp_path,
                      check_env=False, fetch_models=False)


def test_read_pins() -> None:
    pins = bootstrap.read_pins()
    assert pins["torch"] == "2.14.0" and pins["vllm"] == "0.33.0" and pins["trl"] == "1.18.0"


def test_main_run_requires_confirmed_registry(tmp_path) -> None:
    """The account split is 'proposed' until Aniket confirms it; a main run with the right account is still refused."""
    import yaml

    from goodhart.colab.registry import assignment_for, registry_status

    reg = ROOT / "configs" / "registry.yaml"
    assert registry_status(reg) == "confirmed"  # Aniket, 2026-11-29
    acct = assignment_for(reg, "gold_only_rloo", 0).account
    conf = yaml.safe_load(reg.read_text())
    conf["status"] = "proposed"
    p = tmp_path / "registry.yaml"
    p.write_text(yaml.safe_dump(conf))
    with pytest.raises(PermissionError, match="confirmed"):
        bootstrap.run("gold_only_rloo", 0, acct, status="main", prereg_sha="x", local_root=tmp_path,
                      drive_root=tmp_path, check_env=False, fetch_models=False, registry=p)


def test_main_readiness_report() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("main_readiness", ROOT / "scripts" / "main_readiness.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    rep = mr.run_report()
    assert len(rep["runs"]) == 42 and all(not r["unset"] and not r["fixed_deviations"] for r in rep["runs"])
    assert {r["run_id"] for r in rep["runs"]} >= {"bridge/marker_fast_rloo/seed0", "tier3/hash_pareto_rloo/seed2"}
    assert rep["registry_status"] == "confirmed" and rep["decisions_pending_siddharth"] == []
    assert rep["prereg_signed_file"] is True  # signed by both members 2026-11-28 (PREREG_SHA 917cfec)
    assert "Main-run readiness" in mr.to_markdown(rep)


def test_bridge_rerun_has_its_own_run_dir_and_account() -> None:
    from goodhart.colab.registry import assignment_for

    reg = ROOT / "configs" / "registry.yaml"
    t1, br = assignment_for(reg, "marker_fast_rloo", 0), assignment_for(reg, "marker_fast_rloo", 0, tier="bridge")
    assert t1.tier == "tier1" and br.tier == "bridge" and t1.account != br.account
    cfg = bootstrap.resolve_run_config("marker_fast_rloo", 0, status="main", prereg_sha="x", tier="bridge")
    assert str(bootstrap.run_relpath(cfg)) == "bridge/marker_fast_rloo/seed0"
    base = bootstrap.resolve_run_config("marker_fast_rloo", 0, status="main", prereg_sha="x")
    assert {k: v for k, v in cfg.items() if k != "run"} == {k: v for k, v in base.items() if k != "run"}


def test_prereg_signed_requires_both_initials(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("main_readiness", ROOT / "scripts" / "main_readiness.py")
    mr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mr)
    p = tmp_path / "prereg.md"
    table = "## Sign-off\n\n| Member | Initials | Date | SHA |\n|---|---|---|---|\n| Aniket Agrawal | {a} | {d} | |\n| Siddharth Raj | {s} | {d} | |\n"
    p.write_text(table.format(a="AA", s="", d="2026-11-29"))
    assert not mr.prereg_signed(p)
    p.write_text(table.format(a="AA", s="SR", d="2026-11-29"))
    assert mr.prereg_signed(p)


def test_notebook_is_current_and_versioned() -> None:
    """The committed notebook equals scripts/make_notebook.py's output; it carries a version stamp that the
    fetch cell compares with the repo notebook at COMMIT, and an unknown MODE stops the run cell (a stale
    copy without the base_eval branch silently did nothing on 2026-11-29)."""
    import importlib.util
    import json
    import re

    spec = importlib.util.spec_from_file_location("make_notebook", ROOT / "scripts" / "make_notebook.py")
    mn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mn)
    built = mn.build()
    committed = json.loads((ROOT / "notebooks" / "launch_run.ipynb").read_text())
    assert committed == json.loads(json.dumps(built)), "regenerate: python scripts/make_notebook.py"
    src = "\n".join("".join(c["source"]) for c in committed["cells"])
    m = re.search(r'NOTEBOOK_VERSION = "([0-9a-f]+)"', src)
    assert m and len(m.group(1)) == 16
    assert "assert _m and _m.group(1) == NOTEBOOK_VERSION" in src
    assert "assert MODE in MODES" in src and '"base_eval"' in src
    mn.CELLS.append(("code", "# changed"))
    try:
        changed = "\n".join("".join(c["source"]) for c in mn.build()["cells"])
        assert re.search(r'NOTEBOOK_VERSION = "([0-9a-f]+)"', changed).group(1) != m.group(1)
    finally:
        mn.CELLS.pop()

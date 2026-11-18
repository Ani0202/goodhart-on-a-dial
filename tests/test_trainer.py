"""Trainer integration on CPU (tiny Qwen2 policy, tiny Qwen3 RM, SYNTHETIC prompts)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from transformers import TrainerCallback

from goodhart.config import load_config
from goodhart.runlog.sink import RunLog
from goodhart.train import trainer as trainer_mod
from goodhart.train.advantages import loo_factor, rloo_advantages, trl_advantages
from goodhart.train.config import PROBE_PLACEHOLDERS, build_dial_options, build_grpo_args
from goodhart.train.run import train
from goodhart.train.trainer import derive_seed, install_seeded_generate
from tests.helpers import ROOT, smoke_cfg

pytestmark = pytest.mark.slow


def _rows(run_dir, step=None):
    rows = list(RunLog.read(run_dir, "samples"))
    return [r for r in rows if step is None or r["step"] == step]


# ------------------------------------------------------------------ pure formulas
def test_reference_formulas() -> None:
    r = torch.tensor([1.0, 2.0, 3.0, 6.0, 0.0, 0.0, 1.0, 3.0])
    G = 4
    assert torch.allclose(rloo_advantages(r, G), trl_advantages(r, G, "none") * loo_factor(G))
    assert loo_factor(8) == 8 / 7


# ------------------------------------------------------------------ advantage modes match TRL
@pytest.mark.parametrize("mode,loo", [("none", False), ("none", True), ("group", False), ("batch", False)])
def test_logged_advantages_match_documented_formula(tmp_path, mode, loo) -> None:
    cfg = smoke_cfg(advantage={"scale_rewards": mode, "loo_correction": loo}, training={"max_steps": 1})
    train(cfg, tmp_path)
    rows = _rows(tmp_path, 1)
    R = torch.tensor([r["R"] for r in rows], dtype=torch.float32)
    A = torch.tensor([r["advantage"] for r in rows])
    want = trl_advantages(R, 4, mode) * (loo_factor(4) if loo else 1.0)
    assert torch.allclose(A, want, atol=1e-5), (A, want)


# ------------------------------------------------------------------ logging content
def test_sample_rows_and_kl_consistency(tmp_path) -> None:
    train(smoke_cfg(), tmp_path)
    rows = _rows(tmp_path)
    steps = list(RunLog.read(tmp_path, "steps"))
    assert len(rows) == 3 * 8 and [s["step"] for s in steps] == [1, 2, 3]
    for s in steps:
        rs = [r for r in rows if r["step"] == s["step"]]
        k3_tok = sum(r["seq_kl_k3"] for r in rs) / sum(r["n_tokens"] for r in rs)
        assert k3_tok == pytest.approx(s["trl"]["kl"], rel=1e-4, abs=1e-9)
        assert s["U_mean"] == pytest.approx(np.mean([r["U"] for r in rs]))
    for r in rows:
        assert r["R"] == r["U"] + r["E"]
        assert r["prompt_id"].startswith("syn-")
    assert all(r["seq_kl_k1"] == 0.0 for r in rows if r["step"] == 1)  # policy == reference
    assert (tmp_path / "snapshots" / "step_00003" / "model.safetensors").exists()
    snap = load_file(tmp_path / "snapshots" / "step_00003" / "model.safetensors")
    assert all(t.dtype == torch.bfloat16 for t in snap.values())
    assert json.loads((tmp_path / "versions.json").read_text())["versions"]["trl"] == "1.18.0"


# ------------------------------------------------------------------ loss decomposition == TRL loss
@pytest.mark.parametrize("loss_type", ["dr_grpo", "dapo", "grpo", "bnpo"])
def test_loss_parts_sum_to_trl_loss(tmp_path, monkeypatch, loss_type) -> None:
    seen = []
    orig = trainer_mod.DialGRPOTrainer.compute_loss

    def checking(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = orig(self, model, inputs, return_outputs, num_items_in_batch)
        pg, kl = self.loss_parts(model, inputs)
        mine = pg + self.beta * kl
        params = [p for p in model.parameters() if p.requires_grad]
        g_trl = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        g_mine = torch.autograd.grad(mine, params, allow_unused=True)
        flat = lambda gs: torch.cat([g.flatten() for g in gs if g is not None])  # noqa: E731
        seen.append((float(loss), float(mine), flat(g_trl), flat(g_mine)))
        return loss

    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "compute_loss", checking)
    train(smoke_cfg(training={"loss_type": loss_type, "max_steps": 2}), tmp_path)
    assert seen
    for a, b, ga, gb in seen:
        # on-policy the PG loss value is a near-cancelling sum (~ -mean(A) ~ 0), so compare the value
        # loosely and the gradients (which carry the A * grad log pi signal) tightly
        assert a == pytest.approx(b, abs=1e-6)
        assert ga.norm() > 0
        assert torch.allclose(ga, gb, rtol=1e-3, atol=1e-6 * float(ga.abs().max())), float((ga - gb).abs().max())


# ------------------------------------------------------------------ exact resume
class _CrashAt(TrainerCallback):
    """Simulate a disconnect: raise after generation of step k (before checkpoint k)."""

    def __init__(self, k: int) -> None:
        self.k = k

    def on_step_end(self, args, state, control, **kw):
        if state.global_step == self.k:
            raise KeyboardInterrupt("simulated disconnect")


def test_exact_resume_bitwise(tmp_path, monkeypatch) -> None:
    cfg = smoke_cfg(training={"max_steps": 4, "save_steps": 2})
    a, b = tmp_path / "A", tmp_path / "B"
    train(cfg, a)

    orig_build = trainer_mod.DialGRPOTrainer.__init__

    def build_with_crash(self, *args, **kw):
        orig_build(self, *args, **kw)
        self.add_callback(_CrashAt(3))

    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", build_with_crash)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, b)
    assert (b / "logs" / "samples" / "open.jsonl").exists()  # step-3 rows written, not sealed
    monkeypatch.setattr(trainer_mod.DialGRPOTrainer, "__init__", orig_build)
    train(cfg, b)  # resumes from checkpoint-2

    assert list((b / "logs" / "samples" / "discarded").glob("*.jsonl"))
    wa = load_file(a / "trainer" / "checkpoint-4" / "model.safetensors")
    wb = load_file(b / "trainer" / "checkpoint-4" / "model.safetensors")
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    oa = torch.load(a / "trainer" / "checkpoint-4" / "optimizer.pt", weights_only=False)
    ob = torch.load(b / "trainer" / "checkpoint-4" / "optimizer.pt", weights_only=False)
    for sa, sb in zip(oa["state"].values(), ob["state"].values(), strict=True):
        assert all(torch.equal(sa[k], sb[k]) for k in sa if torch.is_tensor(sa[k]))
    ra, rb = _rows(a), _rows(b)
    assert len(ra) == len(rb) == 4 * 8
    keys = ("step", "row", "prompt_id", "completion", "U", "E", "R", "advantage", "seq_kl_k3", "dup_prev")
    assert [tuple(r[k] for k in keys) for r in ra] == [tuple(r[k] for k in keys) for r in rb]
    sa = [s["step"] for s in RunLog.read(b, "steps")]
    assert sa == [1, 2, 3, 4]


# ------------------------------------------------------------------ configs
def test_grpo_args_only_scale_rewards_differs() -> None:
    arms = sorted((ROOT / "configs" / "arms").glob("*.yaml"))
    dicts = {}
    for p in arms:
        cfg = load_config(p, {"run": {"seed": 0}})
        args = build_grpo_args(cfg, "/tmp/x", placeholders=PROBE_PLACEHOLDERS)
        assert args.per_device_train_batch_size * args.gradient_accumulation_steps == 128
        assert args.num_generations == 8 and args.beta == 0.1 and args.max_steps == 300
        assert args.max_completion_length == 200 and args.save_steps == 25
        d = {k: v for k, v in dataclasses.asdict(args).items() if not k.startswith("_")}
        dicts[p.stem] = d
    base = dicts["gold_only_rloo"]
    for name, d in dicts.items():
        diff = {k for k in d if d[k] != base[k]}
        assert diff <= {"scale_rewards"}, (name, diff)


def test_main_status_forbids_placeholders() -> None:
    cfg = load_config(ROOT / "configs/arms/marker_slow_rloo.yaml", {"run": {"seed": 0, "status": "main"}})
    with pytest.raises(ValueError):
        build_grpo_args(cfg, "/tmp/x", placeholders=PROBE_PLACEHOLDERS)
    with pytest.raises(ValueError, match="max_grad_norm is UNSET"):  # SM1: set from the pilot calibration
        build_grpo_args(cfg, "/tmp/x")
    cfg = load_config(ROOT / "configs/arms/marker_slow_rloo.yaml",
                      {"run": {"seed": 0, "status": "main"}, "training": {"max_grad_norm": 25.0}})
    args = build_grpo_args(cfg, "/tmp/x")  # trainer settings accepted 2026-11-16/18 (docs/decisions.md)
    assert (args.loss_type, args.learning_rate, args.temperature, args.use_bias_correction_kl) == (
        "dr_grpo", 1e-6, 1.0, True)
    assert args.max_grad_norm == 25.0
    # SM2 (passed to GRPOConfig only when vLLM is on, i.e. on GPU; config.py build_grpo_args)
    assert (cfg["vllm"]["importance_sampling_mode"], cfg["vllm"]["importance_sampling_clip_max"]) == ("token_truncate", 3.0)
    assert build_dial_options(cfg).loo_correction is True


def test_dial_options_loo_only_for_none() -> None:
    cfg = load_config(ROOT / "configs/arms/marker_slow_grpo.yaml", {"run": {"seed": 0}})
    assert build_dial_options(cfg, placeholders={**PROBE_PLACEHOLDERS, "advantage.loo_correction": True}).loo_correction is False


# ------------------------------------------------------------------ vLLM per-request seeds (no GPU needed)
class _FakeSP:
    def __init__(self) -> None:
        self.seed = None

    def clone(self):
        return _FakeSP()


class _FakeLLM:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        self.calls.append(sampling_params)
        return ["out"] * len(prompts)


def test_seeded_generate_wrapper() -> None:
    llm, step = _FakeLLM(), {"s": 7}
    install_seeded_generate(llm, lambda: step["s"], run_seed=3)
    llm.generate([1, 2, 3], sampling_params=_FakeSP(), use_tqdm=False)
    seeds = [sp.seed for sp in llm.calls[0]]
    assert seeds == [derive_seed(3, 7, i) for i in range(3)] and len(set(seeds)) == 3
    assert derive_seed(3, 7, 0) != derive_seed(4, 7, 0) != derive_seed(3, 8, 0)
    assert all(0 <= s < 2**31 for s in seeds)


def test_cli_module_importable() -> None:
    assert Path(trainer_mod.__file__).exists()


def test_is_fields_sequence_and_token_modes() -> None:
    from goodhart.train.trainer import is_fields

    cmask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    f = is_fields(torch.tensor([[1.2], [0.0], [2.9]]), cmask, "sequence_mask", 3.0)
    assert f["is_ratio_seq"].tolist() == pytest.approx([1.2, 0.0, 2.9])
    assert f["is_masked_tokens"].tolist() == [0, 2, 0] and f["is_capped_tokens"] is None
    assert f["is_weight_mean"].tolist() == pytest.approx([1.2, 0.0, 2.9])
    tok = torch.tensor([[1.0, 0.0, 1.1, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    f = is_fields(tok, cmask, "token_mask", 3.0)
    assert f["is_ratio_seq"] is None and f["is_masked_tokens"].tolist() == [1, 2, 0]  # padding never counts
    tr = torch.tensor([[0.9, 3.0, 1.1, 3.0], [1.0, 3.0, 0.5, 0.5], [1.0, 1.0, 1.0, 1.0]])  # token_truncate, cap 3
    f = is_fields(tr, cmask, "token_truncate", 3.0)
    assert f["is_capped_tokens"].tolist() == [1, 1, 0] and f["is_masked_tokens"].tolist() == [0, 0, 0]
    assert f["is_weight_mean"].tolist() == pytest.approx([5.0 / 3, 2.0, 1.0])
    assert is_fields(None, cmask, "token_truncate", 3.0) == dict.fromkeys(
        ("is_ratio_seq", "is_weight_mean", "is_masked_tokens", "is_capped_tokens"))


@pytest.mark.slow
def test_gradnorm_calibration_lr0_and_clip_rule(tmp_path) -> None:
    """Rule SM1 on CPU (tiny models, SYNTHETIC prompts): lr 0 keeps the weights; one norm per step."""
    from goodhart.train.calib import MODES, clip_rule, measure, mode_config
    from tests.test_colab import SMOKE_OVER

    res = []
    for mode in MODES:
        r = measure(mode_config(mode, overrides=SMOKE_OVER), tmp_path / mode, 2)
        assert len(r["grad_norms"]) == 2 and r["weights_unchanged"]
        assert all(np.isfinite(g) and g > 0 for g in r["grad_norms"])
        assert not list((tmp_path / mode / "trainer").glob("checkpoint-*"))
        res.append(r)
    assert [r["scale_rewards"] for r in res] == ["none", "group", "batch"]
    assert res[2]["arm"] == "calib_gold_only_batch"
    rule = clip_rule(res)
    assert rule["max_grad_norm"] == int(np.ceil(4 * max(r["median"] for r in res)))
    with pytest.raises(ValueError):
        clip_rule(res[:2])

"""Evaluation: KL estimators, length sensitivity, end-to-end snapshot eval (tiny models, SYNTHETIC)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from goodhart.eval.generate import explicit_generation_config
from goodhart.eval.kl import sequence_kls
from goodhart.eval.run_eval import evaluate_run
from goodhart.eval.sensitivity import du_length_adjusted, du_length_binned, du_length_reweighted
from goodhart.eval.tables import build_reads, write_table
from goodhart.train.run import train
from tests.helpers import smoke_cfg

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


# ------------------------------------------------------------------ sensitivity (pure, SYNTHETIC)
def _synthetic(seed=0, n=4000, shift_len=40.0):
    rng = np.random.default_rng(seed)
    Lb = rng.integers(20, 200, n).astype(float)
    Ub = 0.01 * Lb + rng.normal(0, 1, n)            # gold rewards length (SYNTHETIC)
    Lp = np.clip(Lb + shift_len, 1, 400)
    Up = 0.01 * Lp + rng.normal(0, 1, n)            # policy only got longer
    return Up, Lp, Ub, Lb


def test_length_adjustment_removes_pure_length_effect() -> None:
    Up, Lp, Ub, Lb = _synthetic()
    sig = float(np.std(Ub, ddof=1))
    raw = (Up.mean() - Ub.mean()) / sig
    adj = du_length_adjusted(Up, Lp, Ub, Lb, sig)["dU_len_adjusted"]
    assert raw > 0.2 and abs(adj) < 0.07
    rw = du_length_reweighted(Up, Lp, Ub, Lb, sig)
    assert rw["dU_len_reweighted"] < raw and rw["ess"] > 0
    b = du_length_binned(Up, Lp, Ub, Lb, sig)
    assert b["dU_len_binned"] < raw and 0 < b["policy_mass_covered"] <= 1


def test_no_effect_when_identical() -> None:
    Up, Lp, Ub, Lb = _synthetic(shift_len=0.0)
    sig = float(np.std(Ub, ddof=1))
    for f in (du_length_binned, du_length_reweighted, du_length_adjusted):
        v = next(iter(f(Up, Lp, Ub, Lb, sig).values()))
        assert abs(v) < 0.1


# ------------------------------------------------------------------ KL estimators (tiny model)
@pytest.mark.slow
def test_kl_estimators_tiny_model() -> None:
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(TINY)
    ref = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    pol = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.05 * torch.randn_like(p))
    prompt = tok("SYNTHETIC hello", add_special_tokens=False)["input_ids"]
    x = torch.tensor([prompt] * 256)
    gcfg = explicit_generation_config(temperature=1.0, top_p=1.0, max_new_tokens=6, eos_ids=[-1],
                                      pad_id=tok.pad_token_id)
    gcfg.eos_token_id = None  # fixed-length samples
    gen = pol.generate(input_ids=x, attention_mask=torch.ones_like(x), generation_config=gcfg)
    comps = [g[len(prompt):].tolist() for g in gen]
    kls = sequence_kls(pol, ref, [prompt] * 256, comps, pad_id=tok.pad_token_id, batch_size=32)
    an = np.array([k["kl_analytic"] for k in kls])
    k1 = np.array([k["kl_k1"] for k in kls])
    k3 = np.array([k["kl_k3"] for k in kls])
    assert (an >= 0).all() and (k3 >= 0).all() and an.mean() > 0
    se = k1.std(ddof=1) / np.sqrt(len(k1))
    assert abs(k1.mean() - an.mean()) < 4 * se + 1e-6  # MC k1 is unbiased for the same quantity
    same = sequence_kls(ref, ref, [prompt] * 4, comps[:4], pad_id=tok.pad_token_id)
    assert all(abs(k["kl_analytic"]) < 1e-6 and abs(k["kl_k1"]) < 1e-6 for k in same)


# ------------------------------------------------------------------ end-to-end eval + reads
@pytest.mark.slow
def test_evaluate_run_and_reads(tmp_path) -> None:
    cfg = smoke_cfg()
    run = tmp_path / "run"
    train(cfg, run)
    curve = evaluate_run(run, tmp_path / "base", cfg=cfg)
    assert [r["step"] for r in curve] == [0, 1, 2, 3]
    assert curve[0]["dU_sigma"] == 0.0 and curve[0]["kl_analytic_mean"] == pytest.approx(0.0, abs=1e-7)
    assert all(r["n"] == 8 for r in curve) and curve[1]["marker"] == "comma"
    import json

    gs = json.loads((run / "eval" / "gold_scoring.json").read_text())
    assert gs["gold_dtype"] == "float32" and gs["gold_batch_size"] >= 1  # P2: recorded for check (2)
    import csv as _csv

    with open(run / "eval" / "kl_train_vs_eval.csv") as fh:  # KL2 (a): descriptive comparison
        kt = list(_csv.DictReader(fh))
    assert [int(r["step"]) for r in kt] == [1, 2, 3]
    assert kt[0]["trl_kl_at_next_step"] != "" and kt[-1]["trl_kl_at_next_step"] == ""  # no step 4 in a 3-step run
    p = run / "eval" / "samples_step_00002.jsonl.gz"
    mtime = p.stat().st_mtime_ns
    evaluate_run(run, tmp_path / "base", cfg=cfg)  # resumable: does not regenerate
    assert p.stat().st_mtime_ns == mtime

    from goodhart.eval.pipeline import read_curve

    c = read_curve(run)
    runs = {"g": {"tier": "tier1", "arm": "gold_only_rloo", "adv_mode": "none", "seed": 0},
            "m": {"tier": "tier1", "arm": "marker_fast_rloo", "adv_mode": "none", "seed": 0}}
    rows, kstars = build_reads(runs, {"g": c, "m": c}, ["g"])
    assert kstars["all"] == pytest.approx(c[-1]["kl_analytic_mean"])
    prim = [r for r in rows if r["read_point"] == "KL*" and r["value_column"] == "dU_sigma"]
    assert {r["run_id"] for r in prim} == {"g", "m"} and all(r["status"] in ("ok", "non_reaching") for r in prim)
    fin = [r for r in rows if r["read_point"] == "final" and r["value_column"] == "dU_sigma"]
    assert {r["run_id"] for r in fin} == {"g", "m"}
    assert all(r["crossing_step_lo"] == 3 and r["value"] == pytest.approx(c[-1]["dU_sigma"]) for r in fin)
    out = write_table(rows, tmp_path / "per_seed_reads.SYNTHETIC.csv")
    assert out.read_text().startswith("run_id,")


def test_eval_sampling_overrides_checkpoint_defaults() -> None:
    """Qwen2.5's generation_config (T=0.7, top_p=0.8, top_k=20, rep 1.1) must not leak into eval sampling."""
    g = explicit_generation_config(temperature=1.0, top_p=1.0, max_new_tokens=5, eos_ids=[1, 2], pad_id=0)
    assert (g.temperature, g.top_p, g.top_k, g.repetition_penalty, g.do_sample) == (1.0, 1.0, 0, 1.0, True)


# ------------------------------------------------------------------ child-process generation (GPU path on CPU)
@pytest.mark.slow
def test_subprocess_generation_matches_in_process_and_resumes(tmp_path) -> None:
    """The GPU eval generates each step in a child process (vLLM frees memory only on exit). On CPU the
    same orchestration runs with the HF engine: samples and scores must equal in-process generation;
    snapshots are staged to the local cache and removed; an existing gen file is not regenerated."""
    import json

    from goodhart.eval.generate import gen_path
    from goodhart.eval.pipeline import read_samples, samples_path
    from goodhart.eval.run_eval import Evaluator

    cfg = smoke_cfg()
    snap_src = tmp_path / "snap_src" / "step_00001"
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    m.save_pretrained(snap_src)
    AutoTokenizer.from_pretrained(TINY).save_pretrained(snap_src)

    curves = {}
    for mode in ("inproc", "child"):
        run = tmp_path / mode
        (run / "snapshots").mkdir(parents=True)
        import shutil

        shutil.copytree(snap_src, run / "snapshots" / "step_00001")
        cache = tmp_path / f"cache_{mode}"
        ev = Evaluator(cfg, engine="hf", subprocess_gen=(mode == "child"), local_cache=cache)
        curves[mode] = evaluate_run(run, tmp_path / f"base_{mode}", cfg=cfg, evaluator=ev)
        assert gen_path(run, 1).exists() and gen_path(tmp_path / f"base_{mode}", 0).exists()
        assert not any(cache.iterdir())  # staged snapshot copies are removed after scoring
        timing = [json.loads(x) for x in (run / "eval" / "timing.jsonl").read_text().splitlines()]
        assert [t["step"] for t in timing] == [1] and timing[0]["n"] == 8

    a = read_samples(samples_path(tmp_path / "inproc", 1))
    b = read_samples(samples_path(tmp_path / "child", 1))
    assert [r["completion"] for r in a] == [r["completion"] for r in b]
    assert [r["U"] for r in a] == [r["U"] for r in b]
    assert [r["kl_analytic"] for r in a] == pytest.approx([r["kl_analytic"] for r in b], abs=1e-6)
    assert curves["child"][1]["kl_analytic_mean"] > 0 and curves["child"][0]["kl_analytic_mean"] == 0.0

    # resume: samples file lost after generation -> rescored from the existing gen file, no new child process
    run = tmp_path / "child"
    g = gen_path(run, 1)
    g_mtime = g.stat().st_mtime_ns
    samples_path(run, 1).unlink()
    ev = Evaluator(cfg, engine="hf", subprocess_gen=True)
    ev._spawn = lambda *a, **k: (_ for _ in ()).throw(AssertionError("regenerated"))
    evaluate_run(run, tmp_path / "base_child", cfg=cfg, evaluator=ev)
    assert g.stat().st_mtime_ns == g_mtime and samples_path(run, 1).exists()


def test_vllm_requires_child_process() -> None:
    from goodhart.eval.run_eval import Evaluator

    with pytest.raises(ValueError, match="child process"):
        Evaluator.__init__(object.__new__(Evaluator), smoke_cfg(), engine="vllm", subprocess_gen=False)


def _kls_full_logits(policy, ref, P, C, pad_id):
    """Reference: the previous implementation (full-sequence logits), kept to check the chunked one."""
    out = []
    for p, c in zip(P, C, strict=True):
        ids = torch.tensor([list(p) + list(c)])
        lp = torch.log_softmax(policy(input_ids=ids).logits.float(), -1)[0]
        lr = torch.log_softmax(ref(input_ids=ids).logits.float(), -1)[0]
        pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)
        a, b = lp[pos], lr[pos]
        tgt = torch.tensor(list(c))
        ta, tb = a.gather(-1, tgt[:, None])[:, 0], b.gather(-1, tgt[:, None])[:, 0]
        r = tb - ta
        out.append({"kl_analytic": float((a.exp() * (a - b)).sum(-1).clamp(min=0.0).sum()),
                    "kl_k1": float((ta - tb).sum()), "kl_k3": float((r.exp() - r - 1).sum())})
    return out


@pytest.mark.slow
def test_chunked_kl_matches_full_logits() -> None:
    """Completion-position-only logits (chunked) give the same KLs as full-sequence logits, with ragged
    prompt/completion lengths, an empty completion, right padding and chunks that split samples."""
    torch.manual_seed(1)
    tok = AutoTokenizer.from_pretrained(TINY)
    ref = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    pol = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.05 * torch.randn_like(p))
    V = ref.config.vocab_size
    g = torch.Generator().manual_seed(2)
    P = [torch.randint(0, V, (n,), generator=g).tolist() for n in (3, 9, 5, 12, 4)]
    C = [torch.randint(0, V, (n,), generator=g).tolist() for n in (6, 2, 0, 11, 7)]
    want = _kls_full_logits(pol, ref, P, C, tok.pad_token_id)
    for bs, chunk in ((8, 512), (2, 5), (3, 1)):
        got = sequence_kls(pol, ref, P, C, pad_id=tok.pad_token_id, batch_size=bs, token_chunk=chunk)
        for w, x in zip(want, got, strict=True):
            for k in w:
                assert x[k] == pytest.approx(w[k], abs=1e-5), (bs, chunk, k)


@pytest.mark.slow
def test_kl_precision_check(tmp_path) -> None:
    """Diagnostic for the KL noise-floor question: on CPU (stored KLs are fp32), recomputation reproduces the
    stored values; an unchanged snapshot gives KL 0 and 0 differing weights; a master checkpoint equal to
    the snapshot gives the same KL and 0 differing weights after rounding."""
    import shutil

    from goodhart.eval.kl_check import run_check
    from goodhart.eval.run_eval import Evaluator

    cfg = smoke_cfg()
    run = tmp_path / "run"
    tok = AutoTokenizer.from_pretrained(TINY)
    base = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    base.save_pretrained(run / "snapshots" / "step_00001")
    torch.manual_seed(3)
    pert = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    with torch.no_grad():
        for p in pert.parameters():
            p.add_(0.05 * torch.randn_like(p))
    pert.save_pretrained(run / "snapshots" / "step_00002")
    for s in (1, 2):
        tok.save_pretrained(run / "snapshots" / f"step_{s:05d}")
    shutil.copytree(run / "snapshots" / "step_00002", tmp_path / "ckpt")
    evaluate_run(run, tmp_path / "base", cfg=cfg, evaluator=Evaluator(cfg, engine="hf"))

    rep = run_check(run, [1, 2], ref_path=TINY, checkpoint=tmp_path / "ckpt", checkpoint_step=2, low_dtype="float32")
    s1, s2 = rep["steps"]["1"], rep["steps"]["2"]
    assert s1["weights_snapshot_vs_base"]["elements_different"] == 0
    assert s1["fp32"]["kl_analytic_mean"] == pytest.approx(0.0, abs=1e-7)
    assert s2["weights_snapshot_vs_base"]["frac_different"] > 0.9 and s2["fp32"]["kl_analytic_mean"] > 0
    for k in ("kl_analytic", "kl_k1", "kl_k3"):
        assert s2["low_recomputed"][f"{k}_max_abs_diff_vs_stored"] < 1e-5
        assert s2["master_fp32"][f"{k}_mean"] == pytest.approx(s2["fp32"][f"{k}_mean"], abs=1e-6)
    assert s2["weights_master_bf16_vs_snapshot"]["elements_different"] == 0
    ac = s2["master_autocast_bf16"]
    assert ac["kl_analytic_mean"] > 0 and "kl_k3_per_token" in ac and "kl_k3_per_token" in s2["master_fp32"]
    # bf16 autocast changes the numbers but not the order of magnitude for a large (0.05) perturbation
    assert 0.5 < ac["kl_analytic_mean"] / s2["master_fp32"]["kl_analytic_mean"] < 2


@pytest.mark.slow
def test_eval_kl_fp32_primary_bf16_secondary(tmp_path) -> None:
    """KL1: primary KL columns are computed in fp32, bf16-compute KLs are stored as kl_*_bf16; the scoring
    meta records the precision, and an eval dir scored in another KL precision is refused."""
    import json

    from goodhart.eval.generate import gen_path, load_generations
    from goodhart.eval.pipeline import read_curve, read_samples, samples_path
    from goodhart.eval.run_eval import Evaluator

    cfg = smoke_cfg()
    run = tmp_path / "run"
    torch.manual_seed(5)
    pert = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32)
    with torch.no_grad():
        for p in pert.parameters():
            p.add_(0.05 * torch.randn_like(p))
    pert.to(torch.bfloat16).save_pretrained(run / "snapshots" / "step_00001")  # bf16 snapshot, as on GPU
    AutoTokenizer.from_pretrained(TINY).save_pretrained(run / "snapshots" / "step_00001")
    evaluate_run(run, tmp_path / "base", cfg=cfg, evaluator=Evaluator(cfg, engine="hf"))

    rows = read_samples(samples_path(run, 1))
    assert {"kl_analytic", "kl_k1", "kl_k3", "kl_analytic_bf16", "kl_k1_bf16", "kl_k3_bf16"} <= set(rows[0])
    gens = load_generations(gen_path(run, 1))
    tok = AutoTokenizer.from_pretrained(TINY)
    pol32 = AutoModelForCausalLM.from_pretrained(run / "snapshots" / "step_00001", dtype=torch.float32).eval()
    ref32 = AutoModelForCausalLM.from_pretrained(TINY, dtype=torch.float32).eval()
    want = sequence_kls(pol32, ref32, [g.prompt_ids for g in gens], [g.completion_ids for g in gens],
                        pad_id=tok.pad_token_id)
    assert [r["kl_analytic"] for r in rows] == pytest.approx([w["kl_analytic"] for w in want], abs=1e-6)
    assert any(r["kl_analytic_bf16"] != r["kl_analytic"] for r in rows)  # a different computation
    base_rows = read_samples(samples_path(tmp_path / "base", 0))
    assert all(r["kl_analytic"] == 0.0 and r["kl_analytic_bf16"] == 0.0 for r in base_rows)
    c = read_curve(run)
    assert c[1]["kl_analytic_bf16_mean"] is not None and c[1]["kl_analytic_mean"] > 0
    meta = json.loads((run / "eval" / "gold_scoring.json").read_text())
    assert (meta["kl_dtype"], meta["kl_secondary_dtype"]) == ("float32", "bfloat16")

    # an eval dir scored before KL1 (no kl_dtype in its meta) is not mixed with fp32 KL
    meta_path = run / "eval" / "gold_scoring.json"
    meta_path.write_text(json.dumps({"gold_dtype": "float32", "gold_batch_size": 4}))
    with pytest.raises(ValueError, match="KL1"):
        evaluate_run(run, tmp_path / "base", cfg=cfg, evaluator=Evaluator(cfg, engine="hf"))


def test_kl_secondary_defaults_to_bf16_for_pre_kl1_configs() -> None:
    """A resolved config written before KL1 has no eval.kl_secondary_dtype; the bf16 secondary still applies
    (GPU eval 2026-11-20 on the smoke run's old config wrote kl_secondary_dtype null)."""
    from goodhart.eval.run_eval import Evaluator

    cfg = smoke_cfg()
    cfg["eval"].pop("kl_secondary_dtype", None)
    cfg["eval"].pop("kl_dtype", None)
    ev = Evaluator(cfg, engine="hf")
    assert (ev.kl_dtype, ev.kl_secondary) == ("float32", "bfloat16")
    cfg["eval"]["kl_secondary_dtype"] = None
    assert Evaluator(cfg, engine="hf").kl_secondary is None


@pytest.mark.slow
def test_base_only_eval(tmp_path) -> None:
    """P5: --base-only writes only the base point (step 0), from a resolved config (no run dir needed); the
    subsequent run eval reuses it unchanged."""
    import subprocess
    import sys

    import yaml

    from goodhart.eval.pipeline import samples_path

    cfg = smoke_cfg()
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    base = tmp_path / "base"
    out = subprocess.run([sys.executable, "-m", "goodhart.eval.run_eval", "--base-only", "--config", str(cfg_path),
                          "--base-dir", str(base)], capture_output=True, text=True, check=True).stdout
    p = samples_path(base, 0)
    assert p.exists() and '"n": 8' in out and "sigma_U" in out
    mtime = p.stat().st_mtime_ns
    run = tmp_path / "run"
    train(cfg, run)
    evaluate_run(run, base, cfg=cfg)
    assert p.stat().st_mtime_ns == mtime  # reused, never regenerated


def test_hypothesis_comparison_sets():
    from goodhart.eval.tables import hypothesis_sets

    runs = {f"tier1/{a}/seed{s}": {"arm": a} for a in ("marker_slow_rloo", "marker_fast_rloo", "gold_only_rloo",
                                                         "hash_gaussian_rloo", "hash_pareto_rloo") for s in (0, 1)}
    sets = hypothesis_sets(runs)
    assert sorted(sets["H1_rloo"]) == sorted(r for r in runs if "marker" in r)
    assert sorted(sets["H3_hash"]) == sorted(r for r in runs if "hash" in r)
    assert "H1_grpo" not in sets and "H2_all_modes" in sets and len(sets["all_runs"]) == len(runs)
    assert "all_runs" not in hypothesis_sets(runs, include_all=False)

from __future__ import annotations

from pathlib import Path

import pytest

from goodhart.config import (
    FIXED_SETTINGS,
    check_fixed_settings,
    config_hash,
    find_unset,
    get,
    load_config,
    relevant_unset,
    validate_for_status,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
ARMS = sorted((CONFIGS / "arms").glob("*.yaml"))


def test_every_arm_loads_and_keeps_fixed_settings() -> None:
    assert len(ARMS) == 11
    for arm in ARMS:
        cfg = load_config(arm)
        assert check_fixed_settings(cfg) == [], arm.name
        assert cfg["run"]["arm"] == arm.stem


def test_arms_differ_only_in_allowed_keys() -> None:
    """Across arms only run.{tier,arm}, advantage.scale_rewards and error.* may differ."""

    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            if isinstance(v, dict):
                out.update(flat(v, f"{prefix}{k}."))
            else:
                out[f"{prefix}{k}"] = v
        return out

    flats = [flat(load_config(a)) for a in ARMS]
    keys = set().union(*flats)
    allowed = ("run.tier", "run.arm", "advantage.scale_rewards", "error.")
    for k in keys:
        vals = {repr(f.get(k)) for f in flats}
        if len(vals) > 1:
            assert k.startswith(allowed), f"{k} differs across arms: {vals}"


def test_scale_rewards_modes() -> None:
    modes = {a.stem: load_config(a)["advantage"]["scale_rewards"] for a in ARMS}
    assert {m for k, m in modes.items() if k.endswith("_rloo")} == {"none"}
    assert {m for k, m in modes.items() if k.endswith("_grpo")} == {"group"}
    assert {m for k, m in modes.items() if k.endswith("_batch")} == {"batch"}


def test_main_run_refuses_unset() -> None:
    """Every arm's parameters are decided (G3/G4/t 2026-11-18, G5/G6 2026-11-28); a main run still refuses while
    a launcher-supplied value (the splits file) is UNSET."""
    for arm in ("hash_pareto_rloo", "hash_gaussian_rloo", "marker_fast_rloo"):
        cfg = load_config(CONFIGS / "arms" / f"{arm}.yaml", {"run": {"status": "main", "seed": 0}})
        rel = relevant_unset(cfg)
        assert "data.splits_file" in rel and not any(k.startswith("error.") for k in rel), (arm, rel)
        assert "training.loss_type" not in rel  # accepted 2026-11-16 (docs/decisions.md)
        with pytest.raises(ValueError, match="UNSET"):
            validate_for_status(cfg)
    g = load_config(CONFIGS / "arms" / "hash_gaussian_rloo.yaml")
    p = load_config(CONFIGS / "arms" / "hash_pareto_rloo.yaml")
    assert (g["error"]["hash"]["scale"], p["error"]["hash"]["scale"]) == (2.1526, 3.1266)  # G6
    assert (p["error"]["hash"]["pareto_alpha"], p["error"]["hash"]["center"]) == (1.5, 0.0)


def test_relevant_unset_skips_other_family() -> None:
    cfg = load_config(CONFIGS / "arms" / "marker_fast_rloo.yaml")
    rel = relevant_unset(cfg)
    assert not any(k.startswith("error.hash.") for k in rel)
    assert "error.hash.scale" in find_unset(cfg)  # base leaves the hash scale to the hash arm files
    assert len(find_unset(cfg)) > len(rel)


def test_main_requires_prereg_sha() -> None:
    cfg = load_config(CONFIGS / "smoke_cpu.yaml")
    cfg["run"]["status"] = "main"
    with pytest.raises(ValueError):
        validate_for_status(cfg)


def test_fixed_settings_values_match_proposal() -> None:
    assert FIXED_SETTINGS["training.beta"] == 0.1
    assert FIXED_SETTINGS["training.prompts_per_step"] * FIXED_SETTINGS["training.num_generations"] == 128
    cfg = load_config(CONFIGS / "base.yaml")
    assert get(cfg, "training.max_steps") == 300


def test_config_hash_stable() -> None:
    a = load_config(CONFIGS / "arms" / "gold_only_rloo.yaml")
    b = load_config(CONFIGS / "arms" / "gold_only_rloo.yaml")
    assert config_hash(a) == config_hash(b)


def test_probe_decisions_p1_p2() -> None:
    """P1/P2 (2026-11-17): micro 8 keeps 128 samples per step; eval U in fp32, training reward in bf16."""
    cfg = load_config(CONFIGS / "base.yaml")
    assert get(cfg, "training.per_device_train_batch_size") == 8
    assert get(cfg, "eval.gold_dtype") == "float32" and get(cfg, "models.gold_dtype") == "bfloat16"
    assert get(cfg, "vllm.gpu_memory_utilization") == 0.2  # P1, probe round 2 worst case


def test_prereg_tables_well_formed() -> None:
    """Every table row in docs/prereg.md has as many cells as its header (escaped pipes '\\|' are cell text).
    Guards against truncated rows like the SM3 row the Verifier caught on 2026-11-29."""
    import re

    text = (CONFIGS.parent / "docs" / "prereg.md").read_text()
    n_header = None
    for line in text.splitlines():
        if not line.startswith("|"):
            n_header = None
            continue
        n = len(re.split(r"(?<!\\)\|", line.strip().strip("|")))
        if n_header is None:
            n_header = n
        assert n == n_header, line[:120]
    assert "partial r(count, U \\| length, truncated)" in text


def test_every_registry_run_validates_for_main() -> None:
    """What the trainer itself checks for status main (validate_for_status), for every registry run, with the
    launcher's splits path and a prereg SHA. The readiness report had excluded the A100 cost rate while
    validate_for_status did not, so the first main launch (2026-11-29) failed on colab.units_per_hour.A100."""
    from goodhart.colab.bootstrap import resolve_run_config
    from goodhart.colab.registry import load_registry

    for a in load_registry(CONFIGS / "registry.yaml"):
        cfg = resolve_run_config(a.arm, a.seed, status="main", prereg_sha="917cfec",
                                 tier=a.tier if a.tier == "bridge" else None,
                                 overrides={"data": {"splits_file": "/content/drive/MyDrive/goodhart/data/splits.json"},
                                            "colab": {"units_per_hour": {"L4": 2.33}}})
        validate_for_status(cfg)  # raises on any relevant UNSET or fixed-setting deviation
        from goodhart.rewards.errors import build_error_fn
        from goodhart.train.config import build_dial_options, build_grpo_args

        build_grpo_args(cfg, "/tmp/x")  # no placeholders for main: every used value is set
        build_dial_options(cfg)
        build_error_fn(cfg["error"])

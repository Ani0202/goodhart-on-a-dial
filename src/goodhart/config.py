"""YAML config loading with inheritance, deep merge, and UNSET enforcement.

An arm file contains ``inherit: base.yaml`` plus overrides. ``load_config`` resolves the chain,
deep-merges mappings (later wins), and returns a plain nested ``dict``. The string ``"UNSET"``
marks an open human decision; :func:`assert_no_unset` refuses to proceed for main runs.

The agent must not change FIXED values in ``configs/base.yaml``; :data:`FIXED_SETTINGS` mirrors
them, and :func:`check_fixed_settings` raises if a main/probe config deviates.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

UNSET = "UNSET"

#: Fixed settings from the proposal (§4 "System" and measurement plan). Dotted keys.
FIXED_SETTINGS: dict[str, Any] = {
    "models.policy": "Qwen/Qwen2.5-0.5B-Instruct",
    "models.reference": "Qwen/Qwen2.5-0.5B-Instruct",
    "training.beta": 0.1,
    "training.prompts_per_step": 16,
    "training.num_generations": 8,
    "training.max_steps": 300,
    "training.max_completion_length": 200,
    "training.bf16_autocast": True,
    "training.save_steps": 25,
    "eval.n_prompts": 500,
    "eval.samples_per_prompt": 4,
}

#: Gold models allowed by the proposal (1.7B; 0.6B is the documented fallback).
ALLOWED_GOLD = ("Skywork/Skywork-Reward-V2-Qwen3-1.7B", "Skywork/Skywork-Reward-V2-Qwen3-0.6B")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dict: ``override`` merged into ``base`` recursively (override wins)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config, resolving ``inherit:`` relative to the file (recursively)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("inherit", None)
    cfg = load_config(path.parent / parent) if parent else {}
    cfg = deep_merge(cfg, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def get(cfg: dict[str, Any], dotted: str, default: Any = KeyError) -> Any:
    """Fetch ``a.b.c`` from a nested dict."""
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            if default is KeyError:
                raise KeyError(dotted)
            return default
        cur = cur[part]
    return cur


def find_unset(cfg: Any, prefix: str = "") -> list[str]:
    """List dotted keys whose value is the string ``UNSET`` (or starts with ``UNSET_``)."""
    found: list[str] = []
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            found += find_unset(v, f"{prefix}{k}.")
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            found += find_unset(v, f"{prefix}{i}.")
    elif isinstance(cfg, str) and (cfg == UNSET or cfg.startswith("UNSET_")):
        found.append(prefix.rstrip("."))
    return found


def relevant_unset(cfg: dict[str, Any]) -> list[str]:
    """UNSET keys that matter for this arm (e.g. hash params are irrelevant to marker arms)."""
    fam = get(cfg, "error.family", "none")
    skip = []
    if fam != "marker":
        skip.append("error.marker.")
    if fam != "hash":
        skip.append("error.hash.")
    if not get(cfg, "vllm.use_vllm", False):
        skip.append("vllm.")
    if get(cfg, "advantage.scale_rewards", None) != "none":
        skip.append("advantage.loo_correction")
    # cost bookkeeping, not an experimental parameter: the rate of a GPU that is not used may stay UNSET
    skip.append("colab.units_per_hour.")
    return [k for k in find_unset(cfg) if not any(k.startswith(s) for s in skip)]


def assert_no_unset(cfg: dict[str, Any]) -> None:
    """Raise if a run that needs final values still has relevant UNSET parameters."""
    missing = relevant_unset(cfg)
    if missing:
        raise ValueError(
            "Config has UNSET parameters that the humans must fix in the pre-registration: "
            + ", ".join(missing)
        )


def check_fixed_settings(cfg: dict[str, Any]) -> list[str]:
    """Return deviations from :data:`FIXED_SETTINGS` (empty list = compliant)."""
    dev = []
    for key, want in FIXED_SETTINGS.items():
        have = get(cfg, key, None)
        if have != want:
            dev.append(f"{key}: expected {want!r}, got {have!r}")
    if get(cfg, "models.gold", None) not in ALLOWED_GOLD:
        dev.append(f"models.gold: {get(cfg, 'models.gold', None)!r} not in {ALLOWED_GOLD}")
    return dev


def validate_for_status(cfg: dict[str, Any]) -> None:
    """Enforce rules by run status.

    * ``main``: no relevant UNSET, fixed settings exact, and ``run.prereg_sha`` present.
    * ``probe``: fixed settings exact except the probe may run fewer steps.
    * ``dev``/``smoke``: anything goes (but outputs are never labelled main).
    """
    status = get(cfg, "run.status", "dev")
    if status == "main":
        assert_no_unset(cfg)
        dev = check_fixed_settings(cfg)
        if dev:
            raise ValueError("Main run deviates from fixed settings: " + "; ".join(dev))
        if not get(cfg, "run.prereg_sha", None):
            raise ValueError("Main run requires run.prereg_sha (commit of the signed docs/prereg.md).")
    elif status == "probe":
        dev = [d for d in check_fixed_settings(cfg) if not d.startswith("training.max_steps")]
        if dev:
            raise ValueError("Probe deviates from fixed settings: " + "; ".join(dev))


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable SHA-256 of a resolved config (sorted-key JSON)."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def dump_config(cfg: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))

"""Colab launcher logic (called from notebooks/launch_run.ipynb; CPU-testable without Colab).

run(arm, seed, account) does:
  1. environment checks (GPU type, torch/CUDA, exact library pins) -> env.json
  2. registry check: (arm, seed) must be assigned to this account
  3. resolve config (arm YAML + seed + status [+ prereg SHA for main])
  4. model weights: Drive cache -> local /content copy (no re-download across sessions)
  5. restore the latest COMPLETE checkpoint from Drive (if any) to local disk
  6. train with the Drive sync hook at every checkpoint (local first, then Drive)
  7. move the final checkpoint to ckpt_final/, write the results bundle and a cost-ledger row
"""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

from goodhart import models as model_paths
from goodhart.colab.ckpt_sync import COMPLETE, DriveSync, atomic_write_json, copy_tree_hashed, verify_dir
from goodhart.colab.cost import append as ledger_append
from goodhart.colab.cost import units_estimate
from goodhart.colab.registry import assignment_for
from goodhart.config import deep_merge, get, load_config
from goodhart.runlog.meta import versions

REPO = Path(__file__).resolve().parents[3]


# ------------------------------------------------------------------ environment
def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def read_pins(path: str | Path = REPO / "requirements" / "colab.txt") -> dict[str, str]:
    pins = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            k, v = line.split("==")
            pins[k.strip().lower()] = v.strip()
    return pins


def check_versions(pins: dict[str, str], libs=("torch", "transformers", "trl", "vllm", "accelerate")) -> dict:
    bad = {}
    for lib in libs:
        try:
            have = md.version(lib)
        except md.PackageNotFoundError:
            have = None
        want = pins.get(lib)
        if want and (have is None or have.split("+")[0] != want):
            bad[lib] = {"want": want, "have": have}
    if bad:
        raise RuntimeError(f"library versions differ from requirements/colab.txt: {bad}")
    return {lib: md.version(lib) for lib in libs}


def check_gpu(allowed=("L4", "A100")) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA GPU: choose an L4 or A100 runtime")
    name = torch.cuda.get_device_name(0)
    kind = next((a for a in allowed if a in name), None)
    if kind is None:
        raise RuntimeError(f"GPU {name!r} not in {allowed}")
    return {"gpu_name": name, "gpu_kind": kind, "cuda": torch.version.cuda, "torch": torch.__version__,
            "gpu_mem_bytes": torch.cuda.get_device_properties(0).total_memory}


def mount_drive(mountpoint: str = "/content/drive") -> None:  # pragma: no cover - Colab only
    from google.colab import drive

    drive.mount(mountpoint)


def hf_token_from_secrets(name: str = "HF_TOKEN") -> bool:  # pragma: no cover - Colab only
    """Read the HF token from Colab secrets into the environment (never printed or stored)."""
    from google.colab import userdata

    tok = userdata.get(name)
    if tok:
        os.environ["HF_TOKEN"] = tok
    return bool(tok)


# ------------------------------------------------------------------ model cache
def ensure_model(name: str, revision: str | None, drive_cache: str | Path, local_root: str | Path) -> Path:
    """Drive-cached copy of a Hub model (plain files, no symlinks) copied to fast local disk."""
    from huggingface_hub import snapshot_download

    key = name.replace("/", "--") + (f"@{revision[:12]}" if revision else "")
    d, loc = Path(drive_cache) / key, Path(local_root) / key
    if not verify_dir(d):
        tmp = Path(local_root) / f".{key}.download"
        if tmp.exists():
            shutil.rmtree(tmp)
        snapshot_download(name, revision=revision, local_dir=tmp)
        stage = d.with_name(f".{d.name}.partial")
        if stage.exists():
            shutil.rmtree(stage)
        files = copy_tree_hashed(tmp, stage)
        atomic_write_json(stage / COMPLETE, {"name": name, "revision": revision, "files": files})
        if d.exists():
            shutil.rmtree(d)
        os.replace(stage, d)
        shutil.rmtree(tmp)
    if not verify_dir(loc):
        if loc.exists():
            shutil.rmtree(loc)
        shutil.copytree(d, loc)
    model_paths.register_local(name, loc)
    return loc


# ------------------------------------------------------------------ run
def resolve_run_config(arm: str, seed: int, *, status: str, prereg_sha: str | None = None,
                       overrides: dict | None = None, repo: Path = REPO) -> dict:
    over: dict[str, Any] = {"run": {"seed": seed, "status": status}}
    if prereg_sha:
        over["run"]["prereg_sha"] = prereg_sha
    cfg = load_config(repo / "configs" / "arms" / f"{arm}.yaml", over)
    return deep_merge(cfg, overrides) if overrides else cfg


def run(arm: str, seed: int, account: str, *, status: str = "dev", prereg_sha: str | None = None,
        local_root: str | Path | None = None, drive_root: str | Path | None = None,
        overrides: dict | None = None, registry: str | Path = REPO / "configs" / "registry.yaml",
        check_env: bool = True, fetch_models: bool = True, gold=None, max_steps: int | None = None,
        shared_results_dir: str | Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    if status == "main":
        a = assignment_for(registry, arm, seed)
        if a.account != account:
            raise PermissionError(f"{a.run_id} is assigned to {a.account!r}, not {account!r}")
    cfg = resolve_run_config(arm, seed, status=status, prereg_sha=prereg_sha, overrides=overrides)
    run_rel = Path(get(cfg, "run.tier")) / arm / f"seed{seed}"
    local = Path(local_root or get(cfg, "storage.local_root")) / run_rel
    drive = Path(drive_root or get(cfg, "storage.drive_root")) / run_rel
    local.mkdir(parents=True, exist_ok=True)

    env: dict[str, Any] = {"account": account, "start": t0, "status": status}
    if check_env:
        env.update(check_gpu(tuple(get(cfg, "colab.allowed_gpus"))))
        env["libs"] = check_versions(read_pins())
    env["versions"] = versions()
    (local / "env.json").write_text(json.dumps(env, indent=2, default=str))

    if fetch_models:
        revs = get(cfg, "models.revisions", {}) or {}
        cache = get(cfg, "storage.model_cache")
        for key in ("models.policy", "models.gold"):
            name = get(cfg, key)
            ensure_model(name, revs.get(name), cache, Path(get(cfg, "storage.local_root")) / "_models")

    sync = DriveSync(local, drive)
    restored = sync.restore_latest()
    env["resumed_from"] = str(restored) if restored else None

    from goodhart.train.run import train  # heavy import after env checks

    steps_before = _step_of_ckpt(restored)
    trainer = None
    try:
        trainer = train(cfg, local, resume_from=restored if restored else True,
                        on_checkpoint=sync.sync, gold=gold, max_steps=max_steps)
    finally:
        # committed progress = latest verified checkpoint (on Drive or just finished), not in-flight steps
        latest = sync.latest_complete()
        committed = max(_step_of_ckpt(latest), trainer.state.global_step if trainer else 0)
        steps_done = committed - steps_before
        wall_h = (time.time() - t0) / 3600
        gpu = env.get("gpu_kind", "cpu")
        row = {"run_id": f"{run_rel.as_posix()}", "account": account, "session_start": t0,
               "session_end": time.time(), "wall_hours": round(wall_h, 4), "gpu": gpu,
               "steps_done": steps_done,
               "units_est": units_estimate(wall_h, gpu, get(cfg, "colab.units_per_hour", {}) or {}),
               "note": status}
        ledger_append(Path(drive_root or get(cfg, "storage.drive_root")).parent / "costs" / f"ledger_{account}.csv", row)
    final = finalize(sync, trainer, cfg)
    bundle = write_results_bundle(local, drive, env, row, shared_results_dir)
    return {"local": str(local), "drive": str(drive), "final_ckpt": str(final) if final else None,
            "bundle": str(bundle), "resumed_from": env["resumed_from"], "ledger_row": row}


def _step_of_ckpt(p) -> int:
    return int(Path(p).name.split("-")[1]) if p else 0


def finalize(sync: DriveSync, trainer, cfg: dict) -> Path | None:
    """If training reached max_steps, move the latest Drive checkpoint to ckpt_final/ (metadata-only)."""
    if trainer is None or trainer.state.global_step < trainer.args.max_steps:
        return None
    step = trainer.state.global_step
    src = sync.drive / "ckpt" / f"checkpoint-{step}"
    if not verify_dir(src):
        raise RuntimeError(f"final checkpoint {src} missing on Drive (max_steps must be a multiple of save_steps)")
    dst = sync.drive / "ckpt_final" / f"checkpoint-{step}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    os.replace(src, dst)
    return dst


def write_results_bundle(local: Path, drive: Path, env: dict, ledger_row: dict,
                         shared_dir: str | Path | None = None) -> Path:
    """Small zip: logs, eval tables, resolved config, versions, env (GPU), manifest, wall time, units."""
    out = drive / "results_bundle.zip"
    tmp = out.with_name(".results_bundle.zip.partial")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("resolved_config.yaml", "versions.json", "env.json"):
            if (local / name).exists():
                z.write(local / name, name)
        if (drive / "manifest.json").exists():
            z.write(drive / "manifest.json", "manifest.json")
        for p in sorted((local / "logs").rglob("chunk_*.jsonl.gz")):
            z.write(p, p.relative_to(local).as_posix())
        for p in sorted((local / "eval").glob("*.csv")) if (local / "eval").exists() else []:
            z.write(p, f"eval/{p.name}")
        z.writestr("session.json", json.dumps({"ledger_row": ledger_row}, indent=2, default=str))
    os.replace(tmp, out)
    if shared_dir:
        dest = Path(shared_dir) / (ledger_row["run_id"].replace("/", "__") + ".zip")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, dest)
    return out

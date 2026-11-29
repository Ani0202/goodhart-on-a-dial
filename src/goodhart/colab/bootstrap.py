"""Colab launcher logic (called from notebooks/launch_run.ipynb; CPU-testable without Colab).

run(arm, seed, account) does:
  1. environment checks (GPU type, torch/CUDA, exact library pins) -> env.json
  2. registry check: (arm, seed) must be assigned to this account
  3. resolve config (arm YAML + seed + status [+ prereg SHA for main])
  4. model weights: Drive cache -> local /content copy (no re-download across sessions)
  5. claim the Drive run dir (run_identity.json: config hash + max_steps); refuse a dir that belongs to a
     different config, and return without training if the run already finished (ckpt_final/ verifies)
  6. restore the latest COMPLETE checkpoint from Drive (if any) to local disk
  7. train with the Drive sync hook at every checkpoint (local first, then Drive)
  8. move the final checkpoint to ckpt_final/, write the results bundle and a cost-ledger row

Run dirs: main runs live at <drive_root>/<tier>/<arm>/seed<k>; every other status at
<drive_root>/_<status>/<tier>/<arm>/seed<k>, so smoke/dev output can never mix with a main run.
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
from goodhart.colab.registry import assignment_for, registry_status
from goodhart.config import config_hash, deep_merge, get, load_config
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


def check_gpu_free(min_frac: float = 0.85, mem_get_info=None) -> dict[str, float]:
    """Fail fast if the GPU is already occupied (e.g. a previous run's vLLM engine in the same kernel)."""
    if mem_get_info is None:
        import torch

        mem_get_info = torch.cuda.mem_get_info
    free, total = mem_get_info()
    if free < min_frac * total:
        raise RuntimeError(f"only {free / 2**30:.2f} of {total / 2**30:.2f} GiB GPU memory is free: a previous run "
                           "or model is still loaded in this kernel. Runtime -> Disconnect and delete runtime "
                           "(or Restart session), then Run all.")
    return {"gpu_free_gib_at_start": round(free / 2**30, 3)}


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
                       overrides: dict | None = None, repo: Path = REPO, tier: str | None = None) -> dict:
    """``tier`` overrides the arm's tier, e.g. ``bridge`` for the Tier 2 bridge rerun (an identical (arm, seed)
    run on the other account, stored under its own run dir)."""
    over: dict[str, Any] = {"run": {"seed": seed, "status": status}}
    if tier:
        over["run"]["tier"] = tier
    if prereg_sha:
        over["run"]["prereg_sha"] = prereg_sha
    cfg = load_config(repo / "configs" / "arms" / f"{arm}.yaml", over)
    return deep_merge(cfg, overrides) if overrides else cfg


def run_relpath(cfg: dict) -> Path:
    """Run dir relative to the runs root: main -> <tier>/<arm>/seed<k>; other statuses -> _<status>/<tier>/..."""
    rel = Path(get(cfg, "run.tier")) / get(cfg, "run.arm") / f"seed{get(cfg, 'run.seed')}"
    status = get(cfg, "run.status")
    return rel if status == "main" else Path(f"_{status}") / rel


def base_relpath(cfg: dict) -> Path:
    """Base-model eval dir (shared by all arms of one status) relative to the runs root."""
    status = get(cfg, "run.status")
    return Path("base") if status == "main" else Path(f"_{status}") / "base"


IDENTITY = "run_identity.json"


def claim_run_dir(drive: Path, cfg: dict, max_steps: int) -> dict[str, Any]:
    """Bind a Drive run dir to one (config, max_steps); refuse to resume or overwrite anything else."""
    ident = {"run_dir": run_relpath(cfg).as_posix(), "status": get(cfg, "run.status"),
             "config_sha256": config_hash(cfg), "max_steps": int(max_steps)}
    p = drive / IDENTITY
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k: {"on_drive": old.get(k), "requested": v} for k, v in ident.items() if old.get(k) != v}
        if diff:
            raise RuntimeError(f"{drive} belongs to a different run ({diff}); refusing to resume or overwrite it")
        return old
    if drive.exists() and any(drive.iterdir()):
        raise RuntimeError(f"{drive} has content but no {IDENTITY}; refusing to write into it (inspect it manually)")
    drive.mkdir(parents=True, exist_ok=True)
    atomic_write_json(p, {**ident, "created": time.time()})
    return ident


def run(arm: str, seed: int, account: str, *, status: str = "dev", prereg_sha: str | None = None,
        local_root: str | Path | None = None, drive_root: str | Path | None = None,
        overrides: dict | None = None, registry: str | Path = REPO / "configs" / "registry.yaml",
        check_env: bool = True, fetch_models: bool = True, gold=None, max_steps: int | None = None,
        stop_after: int | None = None, shared_results_dir: str | Path | None = None,
        tier: str | None = None) -> dict[str, Any]:
    """Train (or resume) one (arm, seed). ``stop_after`` (non-main only) stops cleanly after that step's
    checkpoint, without finalizing, to test resume in a new session."""
    t0 = time.time()
    if status == "main":
        if stop_after is not None:
            raise ValueError("stop_after is a resume test and is not allowed for main runs")
        a = assignment_for(registry, arm, seed, tier=tier)
        if a.account != account:
            raise PermissionError(f"{a.run_id} is assigned to {a.account!r}, not {account!r}")
        if registry_status(registry) != "confirmed":
            raise PermissionError(f"{registry}: status is {registry_status(registry)!r}; the account split must be "
                                  "confirmed by Aniket (status: confirmed) before any main run")
    cfg = resolve_run_config(arm, seed, status=status, prereg_sha=prereg_sha, overrides=overrides, tier=tier)
    run_rel = run_relpath(cfg)
    local = Path(local_root or get(cfg, "storage.local_root")) / run_rel
    drive = Path(drive_root or get(cfg, "storage.drive_root")) / run_rel
    target = int(max_steps if max_steps is not None else get(cfg, "training.max_steps"))

    env: dict[str, Any] = {"account": account, "start": t0, "status": status}
    if check_env:
        env.update(check_gpu(tuple(get(cfg, "colab.allowed_gpus"))))
        env.update(check_gpu_free())
        env["libs"] = check_versions(read_pins())

    claim_run_dir(drive, cfg, target)
    sync = DriveSync(local, drive)
    done = sync.final_complete()
    if done is not None:  # finished earlier: never retrain or overwrite a final checkpoint
        if _step_of_ckpt(done) != target:
            raise RuntimeError(f"{done} does not match max_steps={target}")
        return {"local": str(local), "drive": str(drive), "final_ckpt": str(done),
                "bundle": str(drive / "results_bundle.zip"), "resumed_from": None, "already_complete": True,
                "ledger_row": None}

    local.mkdir(parents=True, exist_ok=True)
    env["versions"] = versions()
    (local / "env.json").write_text(json.dumps(env, indent=2, default=str))

    if fetch_models:
        revs = get(cfg, "models.revisions", {}) or {}
        cache = get(cfg, "storage.model_cache")
        for key in ("models.policy", "models.gold"):
            name = get(cfg, key)
            ensure_model(name, revs.get(name), cache, Path(get(cfg, "storage.local_root")) / "_models")

    restored = sync.restore_latest()
    env["resumed_from"] = str(restored) if restored else None

    from goodhart.train.run import train  # heavy import after env checks

    steps_before = _step_of_ckpt(restored)
    trainer = None
    try:
        trainer = train(cfg, local, resume_from=restored if restored else True,
                        on_checkpoint=sync.sync, gold=gold, max_steps=max_steps, stop_after=stop_after)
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
            "bundle": str(bundle), "resumed_from": env["resumed_from"], "already_complete": False,
            "ledger_row": row}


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

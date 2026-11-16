"""Run metadata: git SHA, library versions, hardware. Written to every run dir."""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

LIBS = ("torch", "transformers", "trl", "vllm", "accelerate", "datasets", "numpy", "scipy", "goodhart")


def git_sha(repo: str | Path | None = None) -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True)
        return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def versions() -> dict[str, Any]:
    out: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for lib in LIBS:
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            out[lib] = None
    try:
        import torch

        out["cuda"] = torch.version.cuda
        out["cudnn"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        out["gpu_mem_bytes"] = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None
    except Exception as e:  # pragma: no cover
        out["torch_error"] = repr(e)
    return out


def write_meta(run_dir: str | Path, extra: dict[str, Any] | None = None, repo: str | Path | None = None) -> dict:
    meta = {"git_sha": git_sha(repo), "versions": versions(), **(extra or {})}
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / "versions.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return meta

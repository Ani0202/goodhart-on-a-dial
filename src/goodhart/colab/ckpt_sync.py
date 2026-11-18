"""Disconnect-safe Drive sync and restore (docs/colab.md).

Local first, Drive at checkpoints: training writes to local disk (/content); at each checkpoint s
the hook :func:`DriveSync.sync` uploads to Drive in this order:

1. bf16 snapshot ``snapshots/step_s`` (copied to ``.step_s.partial``, then renamed),
2. the full checkpoint (fp32 weights, optimizer, scheduler, RNG, trainer state, dial_state.json)
   **plus all sealed log chunks so far** (``dial_logs/``), copied to ``ckpt/.checkpoint-s.partial``.
   ``COMPLETE.json`` (per-file SHA-256 + size) is written last, then the dir is renamed to
   ``ckpt/checkpoint-s``. **The rename is the commit point.**
3. Older full checkpoints on Drive are deleted (only the latest is kept; the final is copied to ckpt_final/).
4. Sealed log chunks are mirrored to ``logs/`` (convenience copy), and ``manifest.json`` is rewritten atomically.

Restore (:func:`restore_latest`) picks the highest ``ckpt/checkpoint-N`` whose COMPLETE.json
matches the files present (sizes, and optionally SHA-256). ``*.partial`` dirs are never used.
Logs are rebuilt from the checkpoint's own ``dial_logs/``, so logs and model state always agree.
Snapshots newer than N are moved to ``snapshots_discarded/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

COMPLETE = "COMPLETE.json"
BUF = 8 * 1024 * 1024


def copy_with_hash(src: Path, dst: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while chunk := fi.read(BUF):
            h.update(chunk)
            fo.write(chunk)
            n += len(chunk)
        fo.flush()
        os.fsync(fo.fileno())
    return h.hexdigest(), n


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(BUF):
            h.update(chunk)
    return h.hexdigest()


def copy_tree_hashed(src: Path, dst: Path) -> dict[str, dict[str, Any]]:
    files = {}
    for p in sorted(src.rglob("*")):
        if p.is_file():
            rel = p.relative_to(src).as_posix()
            sha, size = copy_with_hash(p, dst / rel)
            files[rel] = {"sha256": sha, "size": size}
    return files


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True))
    os.replace(tmp, path)


def verify_dir(d: Path, deep: bool = False) -> bool:
    """True if COMPLETE.json exists and every listed file exists with the right size (and hash if deep)."""
    c = d / COMPLETE
    if not c.exists():
        return False
    try:
        meta = json.loads(c.read_text())
    except json.JSONDecodeError:
        return False
    for rel, info in meta["files"].items():
        p = d / rel
        if not p.is_file() or p.stat().st_size != info["size"]:
            return False
        if deep and sha256_file(p) != info["sha256"]:
            return False
    return True


def _step_of(name: str) -> int | None:
    try:
        return int(name.rsplit("-", 1)[1]) if name.startswith("checkpoint-") else int(name.split("_")[1])
    except (IndexError, ValueError):
        return None


class DriveSync:
    def __init__(self, local_run: str | Path, drive_run: str | Path, *, upload_log: list | None = None) -> None:
        self.local = Path(local_run)
        self.drive = Path(drive_run)
        self.upload_log = upload_log if upload_log is not None else []
        self.drive.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ manifest
    def _manifest_path(self) -> Path:
        return self.drive / "manifest.json"

    def manifest(self) -> dict[str, Any]:
        p = self._manifest_path()
        return json.loads(p.read_text()) if p.exists() else {"snapshots": {}, "checkpoints": {}, "uploads": []}

    def _record(self, kind: str, step: int, files: dict, extra: dict | None = None) -> None:
        m = self.manifest()
        size = sum(f["size"] for f in files.values())
        m[kind][str(step)] = {"step": step, "files": files, "bytes": size, "time": time.time(), **(extra or {})}
        m["uploads"].append({"time": time.time(), "kind": kind, "step": step, "bytes": size})
        atomic_write_json(self._manifest_path(), m)
        self.upload_log.append(size)

    # ------------------------------------------------------------------ sync
    def sync_snapshot(self, step: int) -> Path:
        src = self.local / "snapshots" / f"step_{step:05d}"
        dst = self.drive / "snapshots" / f"step_{step:05d}"
        if verify_dir(dst):
            return dst
        tmp = dst.with_name(f".{dst.name}.partial")
        if tmp.exists():
            shutil.rmtree(tmp)
        files = copy_tree_hashed(src, tmp)
        atomic_write_json(tmp / COMPLETE, {"step": step, "files": files})
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp, dst)
        self._record("snapshots", step, files)
        return dst

    def sync_checkpoint(self, step: int, ckpt_dir: str | Path, *, final: bool = False) -> Path:
        ckpt_dir = Path(ckpt_dir)
        root = self.drive / ("ckpt_final" if final else "ckpt")
        dst = root / f"checkpoint-{step}"
        tmp = root / f".checkpoint-{step}.partial"
        if tmp.exists():
            shutil.rmtree(tmp)
        files = copy_tree_hashed(ckpt_dir, tmp)
        for kind in ("samples", "steps"):  # all sealed chunks so far travel with the checkpoint
            for ch in sorted((self.local / "logs" / kind).glob("chunk_*.jsonl.gz")):
                if _step_of(ch.name.replace(".jsonl.gz", "")) <= step:
                    rel = f"dial_logs/{kind}/{ch.name}"
                    sha, size = copy_with_hash(ch, tmp / rel)
                    files[rel] = {"sha256": sha, "size": size}
        atomic_write_json(tmp / COMPLETE, {"step": step, "files": files, "final": final})
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp, dst)  # commit point
        if not final:
            for old in root.glob("checkpoint-*"):
                s = _step_of(old.name)
                if s is not None and s < step:
                    shutil.rmtree(old)
        self._record("checkpoints", step, files, {"final": final})
        return dst

    def mirror_logs(self) -> None:
        for kind in ("samples", "steps"):
            for ch in sorted((self.local / "logs" / kind).glob("chunk_*.jsonl.gz")):
                dst = self.drive / "logs" / kind / ch.name
                if not dst.exists() or dst.stat().st_size != ch.stat().st_size:
                    tmp = dst.with_name(f".{dst.name}.partial")
                    copy_with_hash(ch, tmp)
                    os.replace(tmp, dst)
        for name in ("resolved_config.yaml", "versions.json"):
            if (self.local / name).exists():
                shutil.copy2(self.local / name, self.drive / name)

    def sync(self, step: int, ckpt_dir: str | Path) -> None:
        """Checkpoint hook (DialCallback.on_checkpoint)."""
        if (self.local / "snapshots" / f"step_{step:05d}").exists():
            self.sync_snapshot(step)
        self.sync_checkpoint(step, ckpt_dir)
        self.mirror_logs()
        prune_local_checkpoints(Path(ckpt_dir).parent, keep_step=step)

    # ------------------------------------------------------------------ restore
    def latest_complete(self, deep: bool = False) -> Path | None:
        best = None
        for d in (self.drive / "ckpt").glob("checkpoint-*"):
            s = _step_of(d.name)
            if s is not None and verify_dir(d, deep) and (best is None or s > best[0]):
                best = (s, d)
        return best[1] if best else None

    def final_complete(self, deep: bool = False) -> Path | None:
        """The verified ckpt_final/checkpoint-N if the run already finished, else None."""
        best = None
        for d in (self.drive / "ckpt_final").glob("checkpoint-*"):
            s = _step_of(d.name)
            if s is not None and verify_dir(d, deep) and (best is None or s > best[0]):
                best = (s, d)
        return best[1] if best else None

    def restore_latest(self, deep: bool = False) -> Path | None:
        """Copy the latest complete Drive checkpoint to local and rebuild local logs from it.

        Returns the local checkpoint dir, or None if there is nothing to resume.
        """
        d = self.latest_complete(deep)
        if d is None:
            present = list((self.drive / "ckpt").glob("checkpoint-*"))
            if present:
                raise RuntimeError(f"Drive has checkpoint dirs but none verifies: {present}. "
                                   "Refusing to restart from scratch; inspect manually.")
            return None
        step = _step_of(d.name)
        local_ckpt = self.local / "trainer" / d.name
        if local_ckpt.exists():
            shutil.rmtree(local_ckpt)
        local_ckpt.mkdir(parents=True)
        for p in d.iterdir():
            if p.name in ("dial_logs", COMPLETE):
                continue
            (shutil.copytree if p.is_dir() else shutil.copy2)(p, local_ckpt / p.name)
        for kind in ("samples", "steps"):
            ldir = self.local / "logs" / kind
            ldir.mkdir(parents=True, exist_ok=True)
            for ch in sorted((d / "dial_logs" / kind).glob("chunk_*.jsonl.gz")):
                shutil.copy2(ch, ldir / ch.name)
            for ch in ldir.glob("chunk_*.jsonl.gz"):  # local chunks beyond the checkpoint are stale
                if _step_of(ch.name.replace(".jsonl.gz", "")) > step:
                    disc = ldir / "discarded"
                    disc.mkdir(exist_ok=True)
                    os.replace(ch, disc / ch.name)
        snaps = self.drive / "snapshots"
        for sdir in list(snaps.glob("step_*")) if snaps.exists() else []:
            s = _step_of(sdir.name)
            if s is not None and s > step:
                disc = self.drive / "snapshots_discarded"
                disc.mkdir(exist_ok=True)
                os.replace(sdir, disc / f"{sdir.name}_{int(time.time())}")
        for name in ("resolved_config.yaml", "versions.json"):
            if (self.drive / name).exists() and not (self.local / name).exists():
                shutil.copy2(self.drive / name, self.local / name)
        return local_ckpt


def prune_local_checkpoints(trainer_dir: Path, keep_step: int) -> None:
    for d in Path(trainer_dir).glob("checkpoint-*"):
        s = _step_of(d.name)
        if s is not None and s < keep_step:
            shutil.rmtree(d, ignore_errors=True)

"""TA point 1: the banned phrase must not appear anywhere except the original proposal files."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = re.compile(r"true[\s_-]+quality", re.IGNORECASE)  # built from parts; never literal here
EXCLUDE_PREFIXES = ("docs/proposal/", ".venv/", ".git/")
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".ipynb", ".cfg", ".json", ".csv"}


def _files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.split()
        paths = [ROOT / p for p in out]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = [p for p in ROOT.rglob("*") if p.is_file()]
    keep = []
    for p in paths:
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(EXCLUDE_PREFIXES) or rel.startswith(("verify/", "stats/")):
            continue
        if p.suffix in TEXT_SUFFIXES and p.exists():
            keep.append(p)
    return keep


def test_no_banned_quality_phrase() -> None:
    offenders = []
    for p in _files():
        text = p.read_text(errors="ignore")
        if BANNED.search(text):
            offenders.append(p.relative_to(ROOT).as_posix())
    assert not offenders, f"Use 'gold-relative (reference-model) quality' instead in: {offenders}"

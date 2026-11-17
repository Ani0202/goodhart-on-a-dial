"""Resolve requirements/colab.txt for the Colab platform (Linux x86_64, CPython 3.12 and 3.13) without
installing anything, and write requirements/colab.lock. ``--check`` verifies that colab.lock itself still
resolves on both Pythons (used in CI, so a conflicting pin is caught before it reaches Colab).

    python scripts/lock_colab.py            # regenerate colab.lock
    python scripts/lock_colab.py --check    # CI
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = ["manylinux_2_39_x86_64", "manylinux_2_35_x86_64", "manylinux_2_34_x86_64", "manylinux_2_31_x86_64",
        "manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux_2_24_x86_64", "manylinux_2_17_x86_64",
        "manylinux2014_x86_64", "manylinux1_x86_64", "linux_x86_64", "any"]
PYTHONS = ("3.12", "3.13")


def resolve(req: Path, py: str) -> dict[str, str]:
    with tempfile.TemporaryDirectory() as d:
        report = Path(d) / "report.json"
        cmd = [sys.executable, "-m", "pip", "install", "--dry-run", "--quiet", "--ignore-installed",
               "--implementation", "cp", "--python-version", py, "--only-binary=:all:", "--target", f"{d}/t",
               "--report", str(report), "-r", str(req)]
        for t in TAGS:
            cmd += ["--platform", t]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"resolution FAILED for cp{py}:\n{p.stderr[-3000:]}")
        return {i["metadata"]["name"]: i["metadata"]["version"] for i in json.loads(report.read_text())["install"]}


def main() -> None:
    check = "--check" in sys.argv
    req = ROOT / "requirements" / ("colab.lock" if check else "colab.txt")
    res = {py: resolve(req, py) for py in PYTHONS}
    a, b = res.values()
    if a != b:
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        raise SystemExit(f"cp3.12 and cp3.13 resolve differently: {diff}")
    if check:
        print(f"colab.lock resolves on cp{' and cp'.join(PYTHONS)} ({len(a)} packages)")
        return
    hdr = ["# Full resolution of requirements/colab.txt for Colab (Linux x86_64, CPython 3.12/3.13; identical).",
           f"# Generated {time.strftime('%Y-%m-%d')} by scripts/lock_colab.py (pip --dry-run --report, wheels only).",
           "# Regenerate with: python scripts/lock_colab.py ; CI verifies it still resolves."]
    out = ROOT / "requirements" / "colab.lock"
    out.write_text("\n".join(hdr + [f"{n}=={v}" for n, v in sorted(a.items())]) + "\n")
    print(f"wrote {out} ({len(a)} packages)")


if __name__ == "__main__":
    main()

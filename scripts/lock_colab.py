"""Resolve requirements/colab.txt for Colab (Linux x86_64) without installing, and freeze the result.

Must run ON Linux x86_64 with the target CPython: pip's --platform only selects wheel tags, while
environment markers (platform_system, sys_platform, python_version, ...) are evaluated on the host.
A lock produced on macOS is therefore wrong (it omitted torch's Linux-only nvidia-* deps).

    python scripts/lock_colab.py --write requirements/colab-py312.lock   # on Linux, Python 3.12
    python scripts/lock_colab.py --check                                 # CI: regenerate and compare
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAGS = [f"manylinux_2_{m}_x86_64" for m in range(40, 16, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64",
                                                                 "manylinux1_x86_64", "linux_x86_64", "any"]


def lock_path() -> Path:
    return ROOT / "requirements" / f"colab-py{sys.version_info.major}{sys.version_info.minor}.lock"


def resolve(req: Path) -> dict[str, str]:
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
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


def render(pkgs: dict[str, str]) -> str:
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    hdr = [f"# Full resolution of requirements/colab.txt for Colab: Linux x86_64, CPython {py}.",
           f"# Generated on {platform.system()} {platform.machine()} by scripts/lock_colab.py "
           f"({time.strftime('%Y-%m-%d')}); CI regenerates and compares it."]
    return "\n".join(hdr + [f"{n}=={v}" for n, v in sorted(pkgs.items(), key=lambda kv: kv[0].lower())]) + "\n"


def body(text: str) -> list[str]:
    return [x for x in text.splitlines() if x and not x.startswith("#")]


def main() -> None:
    if (platform.system(), platform.machine()) != ("Linux", "x86_64") and "--force" not in sys.argv:
        raise SystemExit("run on Linux x86_64 (markers are evaluated on the host); see module docstring")
    text = render(resolve(ROOT / "requirements" / "colab.txt"))
    if "--write" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--write") + 1])
        out.write_text(text)
        print(f"wrote {out} ({len(body(text))} packages)")
        return
    if "--check" in sys.argv:
        gen = ROOT / "requirements" / f"{lock_path().stem}.generated"
        gen.write_text(text)
        cur = lock_path()
        if not cur.exists() or body(cur.read_text()) != body(text):
            old, new = set(body(cur.read_text())) if cur.exists() else set(), set(body(text))
            print(f"{cur.name} is missing or stale. Only in committed: {sorted(old - new)[:40]}; "
                  f"only in fresh resolution: {sorted(new - old)[:40]}")
            raise SystemExit(1)
        print(f"{cur.name} matches a fresh Linux resolution ({len(body(text))} packages)")


if __name__ == "__main__":
    main()

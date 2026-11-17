"""Resolve requirements/colab.txt for Colab (Linux x86_64) without installing, and freeze the result.

Must run ON Linux x86_64 with the target CPython: pip's --platform only selects wheel tags, while
environment markers (platform_system, sys_platform, python_version, ...) are evaluated on the host.
A lock produced on macOS is therefore wrong (it omitted torch's Linux-only nvidia-* deps).

    python scripts/lock_colab.py --write requirements/colab-py312.lock   # on Linux, Python 3.12
    python scripts/lock_colab.py --check                                 # CI: verify the committed lock

--check verifies the committed lock without depending on what PyPI published today:
  1. resolving the lock itself (with dependency resolution, on Linux) yields exactly the lock, so it is
     closed under its dependencies (no Linux-only dep missing) and internally consistent;
  2. every pin in requirements/colab.txt appears in the lock with the same version.
A fresh resolution of colab.txt is also written to *.generated and its drift printed, for information
only: new upstream releases of unpinned transitive deps do not make the committed lock wrong.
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


def canon(name: str) -> str:
    return name.lower().replace("_", "-").replace(".", "-")


def pins(text: str) -> dict[str, str]:
    out = {}
    for line in body(text):
        name, _, ver = line.split("#")[0].strip().partition("==")
        if ver:
            out[canon(name)] = ver.strip()
    return out


def render(pkgs: dict[str, str]) -> str:
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    hdr = [f"# Full resolution of requirements/colab.txt for Colab: Linux x86_64, CPython {py}.",
           f"# Generated on {platform.system()} {platform.machine()} by scripts/lock_colab.py "
           f"({time.strftime('%Y-%m-%d')}); CI verifies it (closure + colab.txt pins)."]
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
        cur = lock_path()
        if not cur.exists():
            raise SystemExit(f"{cur.name} is missing; generate it with --write on Linux")
        locked = pins(cur.read_text())
        errors = []
        closed = {canon(n): v for n, v in resolve(cur).items()}
        if closed != locked:
            errors.append(f"resolving {cur.name} itself does not reproduce it: only in lock "
                          f"{sorted(set(locked.items()) - set(closed.items()))[:40]}; pulled in "
                          f"{sorted(set(closed.items()) - set(locked.items()))[:40]}")
        for n, v in pins((ROOT / "requirements" / "colab.txt").read_text()).items():
            if locked.get(n) != v:
                errors.append(f"colab.txt pins {n}=={v} but {cur.name} has {locked.get(n)}")
        gen = ROOT / "requirements" / f"{cur.stem}.generated"
        gen.write_text(text)
        fresh = pins(text)
        drift = sorted(f"{n} {locked.get(n)} -> {fresh.get(n)}" for n in set(locked) | set(fresh)
                       if locked.get(n) != fresh.get(n))
        print(f"info: upstream drift vs a fresh resolution today ({len(drift)}): {drift[:40]}")
        if errors:
            print("\n".join(errors))
            raise SystemExit(1)
        print(f"{cur.name} OK: closed under dependencies on Linux, consistent with colab.txt ({len(locked)} packages)")

if __name__ == "__main__":
    main()

"""Model-path resolution: configs name models by HF id; the Colab launcher registers local copies.

``resolve(name)`` returns (path_or_id, revision). With no registration, the HF id and the pinned
revision from ``models.revisions`` are used, so configs and their hashes never contain local paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ENV = "GOODHART_MODEL_PATHS"  # JSON {hf_id: local_dir}; inherited by subprocesses (probe workers)
_LOCAL: dict[str, str] = {}
_REVISIONS: dict[str, str] = {}


def register_local(name: str, path: str | Path) -> None:
    _LOCAL[name] = str(path)
    env = json.loads(os.environ.get(ENV, "{}"))
    env[name] = str(path)
    os.environ[ENV] = json.dumps(env)


def set_revisions(revs: dict[str, str] | None) -> None:
    _REVISIONS.clear()
    _REVISIONS.update(revs or {})


def resolve(name: str) -> tuple[str, str | None]:
    if name in _LOCAL:
        return _LOCAL[name], None
    env = json.loads(os.environ.get(ENV, "{}"))
    if name in env:
        return env[name], None
    return name, _REVISIONS.get(name)


def clear() -> None:
    _LOCAL.clear()
    _REVISIONS.clear()
    os.environ.pop(ENV, None)

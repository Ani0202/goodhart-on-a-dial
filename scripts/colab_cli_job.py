"""Run one launch-notebook job on a Colab CLI session (no browser, no GitHub token on the VM).

Sent to the remote kernel by ``colab exec -s <session> -f scripts/colab_cli_job.py --timeout 0
--env GOODHART_PARAMS='<json>'`` (see ``scripts/colab_cli_launch.py``). It executes the code cells of
``notebooks/launch_run.ipynb`` **at the pinned COMMIT**, so the run code path is the notebook's own,
with four cell substitutions that the CLI needs:

* parameters cell  -> built from GOODHART_PARAMS (NOTEBOOK_VERSION read from the notebook itself);
* Drive-mount cell -> assert that Drive is already mounted (``colab drivemount`` is done by a human);
* repo-fetch cell  -> clone from a git bundle uploaded to ``/content/goodhart.bundle`` (a real git repo,
  so ``git_sha`` in versions.json is recorded exactly as in a browser run), checkout COMMIT, assert HEAD;
* HF-token cell    -> the same cell without ``google.colab.userdata`` (all models are public/ungated);
* final unmount cell is skipped: the session is reused for the next job, so Drive stays mounted
  (Drive syncs in the background; each run's checkpoints are only valid once COMPLETE.json lands).

Stdlib only until the notebook's own install cell runs.
"""

from __future__ import annotations

import json
import os
import re

NB_PATH = "notebooks/launch_run.ipynb"
REPO_DIR = "/content/goodhart-on-a-dial"
BUNDLE = "/content/goodhart.bundle"
PARAM_KEYS = ("MODE", "ARM", "SEED", "TIER", "ACCOUNT", "STATUS", "COMMIT", "PREREG_SHA", "UNITS_PER_HOUR",
              "STOP_AFTER", "DRIVE_ROOT")
DEFAULTS = {"TIER": None, "PREREG_SHA": None, "UNITS_PER_HOUR": None, "STOP_AFTER": None,
            "DRIVE_ROOT": "/content/drive/MyDrive/goodhart"}

MOUNT_CHECK = """import os
assert os.path.isdir('/content/drive/MyDrive'), "Drive is not mounted: a human runs `colab drivemount -s <session>`"
os.makedirs(DRIVE_ROOT, exist_ok=True)
print("Drive mounted; DRIVE_ROOT =", DRIVE_ROOT)"""

FETCH_FROM_BUNDLE = f"""# --- repo at the pinned commit from the uploaded git bundle (no token on the VM) ---
import os, subprocess
assert os.path.exists({BUNDLE!r}), "upload the git bundle first (scripts/colab_cli_launch.py does this)"
if not os.path.exists({REPO_DIR!r}):
    subprocess.run(["git", "clone", "-q", {BUNDLE!r}, {REPO_DIR!r}], check=True)
subprocess.run(["git", "-C", {REPO_DIR!r}, "fetch", "-q", {BUNDLE!r}, "+refs/heads/*:refs/remotes/bundle/*"], check=True)
subprocess.run(["git", "-C", {REPO_DIR!r}, "checkout", "-q", "--detach", COMMIT], check=True)
subprocess.run(["git", "-C", {REPO_DIR!r}, "remote", "set-url", "origin",
                "https://github.com/Ani0202/goodhart-on-a-dial.git"], check=True)
head = subprocess.run(["git", "-C", {REPO_DIR!r}, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == COMMIT, (head, COMMIT)
dirty = subprocess.run(["git", "-C", {REPO_DIR!r}, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
assert not dirty, dirty
print("repo at", head, "(from bundle)")"""


def params_cell(params: dict, notebook_version: str) -> str:
    unknown = set(params) - set(PARAM_KEYS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    p = {**DEFAULTS, **params}
    missing = [k for k in PARAM_KEYS if k not in p]
    if missing:
        raise ValueError(f"missing parameters {missing}")
    if not re.fullmatch(r"[0-9a-f]{40}", str(p["COMMIT"])):
        raise ValueError("COMMIT must be a full 40-hex git SHA")
    lines = ["# --- parameters (colab_cli_job) ---"] + [f"{k} = {p[k]!r}" for k in PARAM_KEYS]
    lines.append(f"NOTEBOOK_VERSION = {notebook_version!r}")
    return "\n".join(lines)


def job_cells(nb: dict, params: dict) -> list[tuple[str, str]]:
    """(label, source) for every cell to execute, in order. Raises if the notebook layout is unexpected."""
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    m = re.search(r'NOTEBOOK_VERSION = "([0-9a-f]+)"', code[0]) if code else None
    if not (code and code[0].startswith("# --- parameters ---") and m):
        raise ValueError("first code cell is not the versioned parameters cell")
    out: list[tuple[str, str]] = [("parameters", params_cell(params, m.group(1)))]
    seen = {"mount": 0, "fetch": 0, "hf": 0, "unmount": 0}
    for src in code[1:]:
        if "drive.flush_and_unmount()" in src:
            seen["unmount"] += 1
            continue
        if "drive.mount(" in src:
            seen["mount"] += 1
            out.append(("drive (already mounted)", MOUNT_CHECK))
        elif "x-access-token" in src:
            seen["fetch"] += 1
            out.append(("repo from bundle", FETCH_FROM_BUNDLE))
        elif "userdata.get('HF_TOKEN')" in src:
            seen["hf"] += 1
            _head, sep, rest = src.partition("del tok\n")
            if not sep or "userdata" in rest:
                raise ValueError("HF-token cell layout changed")
            out.append(("gpu + versions", "import os\n" + rest))
        else:
            if "userdata" in src or "google.colab" in src:
                raise ValueError(f"unhandled Colab-only cell: {src[:80]!r}")
            out.append((src.splitlines()[0][:60], src))
    if any(v != 1 for v in seen.values()):
        raise ValueError(f"expected exactly one of each substituted cell, got {seen}")
    return out


STATUS_DIR = "/content/colab_cli_job_status"


def write_status(job_id: str, status: str, **extra) -> None:
    """VM-side marker the launcher polls when its websocket to the kernel drops (the kernel keeps running)."""
    import time

    os.makedirs(STATUS_DIR, exist_ok=True)
    path = os.path.join(STATUS_DIR, f"{job_id}.json")
    with open(path + ".tmp", "w") as f:
        json.dump({"job_id": job_id, "status": status, "time": time.time(), **extra}, f)
    os.replace(path + ".tmp", path)


def main() -> None:  # runs inside the remote IPython kernel
    job_id = os.environ.get("GOODHART_JOB_ID", "unnamed")
    write_status(job_id, "running")
    try:
        _run_job()
    except BaseException as e:
        write_status(job_id, "error", error=repr(e)[:2000])
        raise
    write_status(job_id, "done")


def _run_job() -> None:
    import subprocess

    params = json.loads(os.environ["GOODHART_PARAMS"])
    commit = params["COMMIT"]
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", BUNDLE, REPO_DIR], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "-q", BUNDLE, "+refs/heads/*:refs/remotes/bundle/*"], check=True)
    nb_src = subprocess.run(["git", "-C", REPO_DIR, "show", f"{commit}:{NB_PATH}"], check=True,
                            capture_output=True, text=True).stdout
    ip = get_ipython()  # noqa: F821  (provided by the IPython kernel)
    for label, src in job_cells(json.loads(nb_src), params):
        print(f"\n[colab_cli_job] === {label} ===", flush=True)
        # IPython's own transform turns !shell / %magic lines into calls, exactly as a notebook cell would;
        # executing in the user namespace keeps state across cells; any exception stops the job here.
        exec(compile(ip.transform_cell(src), f"<launch_run cell: {label}>", "exec"), ip.user_ns)
    print("\n[colab_cli_job] DONE", json.dumps({k: params.get(k) for k in ("MODE", "ARM", "SEED", "STATUS")}), flush=True)


if __name__ == "__main__" and "GOODHART_PARAMS" in os.environ:
    main()

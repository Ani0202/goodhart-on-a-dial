"""Generate notebooks/launch_run.ipynb (thin launcher; all logic lives in goodhart.colab.bootstrap)."""

from __future__ import annotations

import json
from pathlib import Path

MD = "markdown"
PY = "code"

CELLS = [
    (MD, """# Goodhart on a Dial — Colab launcher (one (arm, seed) per session)

1. Runtime → Change runtime type → **L4** (or A100). 2. Colab secrets (key icon): add `GITHUB_TOKEN`
(fine-grained, read-only on `Ani0202/goodhart-on-a-dial`) and enable notebook access; `HF_TOKEN` is optional.
3. Set the parameters below, then Runtime → Run all. Re-running after a disconnect **resumes** from
the latest complete checkpoint on Drive. Never paste tokens into this notebook.

`MODE="pilot"` (decisions G8, SM1, SM3): 10k base samples (2,500 pilot prompts × 4) scored by the gold model,
then `pilot_report.md`, then the gradient-norm calibration (RLOO/GRPO/batch-std, 10 lr-0 steps each) giving
`gradnorm/clip_rule.json`. Re-running resumes (finished shards and modes are skipped).

`MODE="base_eval"` (P5): the one canonical base-model eval (step 0, 500 eval prompts × 4) for STATUS, run once by Aniket's
account; it refuses to regenerate an existing base eval. Share `runs/base/eval/` with the other account afterwards.

`MODE="eval"`: evaluates every snapshot of the (ARM, SEED, STATUS) run plus the shared base point (500 eval
prompts × 4; gold U in fp32), writing `eval/curve.csv` and per-step sample files. Each step's generation runs in
its own child process. Re-running resumes.

`MODE="bank"` (G7): best-of-256 base samples on the 200 bank prompts (51,200 samples, gold U in bf16 like the
training reward), written to `bank/_<STATUS>/` (non-main only). Re-running resumes (finished shards are skipped).

`MODE="kl_check"` (diagnostic): for an evaluated non-main run, recomputes the eval KL of every evaluated snapshot in
bf16 and in fp32 (TF32 off), and with the fp32 master weights of `ckpt_final/` if present; writes
`eval/kl_precision_check.json`.

`STATUS`: `probe` (week-1 probe), `smoke` (3-step GPU smoke), `dev`, or `main` (**only after the
pre-registration is signed**; requires `PREREG_SHA` and the registry assignment). Non-main runs are stored under
`runs/_<status>/…`, main runs under `runs/<tier>/…`. Re-running a finished run returns `already_complete` and
never retrains. **Start each run in a fresh runtime** (Runtime → Disconnect and delete runtime): vLLM does not
free GPU memory inside a kernel."""),
    (PY, """# --- parameters ---
MODE = "probe"          # probe | probe_diag | smoke | pilot | bank | train | base_eval | eval | kl_check
ARM = "gold_only_rloo"  # one of configs/arms/*.yaml
SEED = 0
TIER = None             # None = the arm's own tier; "bridge" only for the Tier 2 bridge rerun (registry)
ACCOUNT = "aniket"      # aniket | siddharth (must match configs/registry.yaml for main runs)
STATUS = "probe"        # probe | smoke | dev | main
COMMIT = "REPLACE_WITH_PINNED_SHA"   # full git SHA of the repo version to run
PREREG_SHA = None       # commit SHA of the signed docs/prereg.md (main runs only)
UNITS_PER_HOUR = None   # read from the Colab UI for this GPU, e.g. 1.94 for L4 (used for estimates)
STOP_AFTER = None       # smoke resume test only: stop cleanly after this step (e.g. 2), then re-run in a new runtime
DRIVE_ROOT = "/content/drive/MyDrive/goodhart"
NOTEBOOK_VERSION = "__NOTEBOOK_VERSION__"  # do not edit: must match the repo notebook at COMMIT
"""),
    (PY, "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
    (PY, """from google.colab import drive
drive.mount('/content/drive')
import os; os.makedirs(DRIVE_ROOT, exist_ok=True)"""),
    (PY, """# --- fetch the private repo at the pinned commit (token from Colab secrets; never printed) ---
import os, subprocess
from google.colab import userdata
assert COMMIT != "REPLACE_WITH_PINNED_SHA", "set COMMIT to a full git SHA"
tok = userdata.get('GITHUB_TOKEN')
url = f"https://x-access-token:{tok}@github.com/Ani0202/goodhart-on-a-dial.git"
if not os.path.exists('/content/goodhart-on-a-dial'):
    subprocess.run(["git", "clone", "-q", url, "/content/goodhart-on-a-dial"], check=True, capture_output=True)
subprocess.run(["git", "-C", "/content/goodhart-on-a-dial", "fetch", "-q", url], check=True, capture_output=True)
subprocess.run(["git", "-C", "/content/goodhart-on-a-dial", "checkout", "-q", COMMIT], check=True, capture_output=True)
subprocess.run(["git", "-C", "/content/goodhart-on-a-dial", "remote", "set-url", "origin",
                "https://github.com/Ani0202/goodhart-on-a-dial.git"], check=True)
del tok, url
head = subprocess.run(["git", "-C", "/content/goodhart-on-a-dial", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
assert head == COMMIT, (head, COMMIT)
print("repo at", head)
import json as _json, re as _re
_repo_nb = "".join("".join(c["source"]) for c in _json.load(open("/content/goodhart-on-a-dial/notebooks/launch_run.ipynb"))["cells"])
_m = _re.search(r'NOTEBOOK_VERSION = "([0-9a-f]+)"', _repo_nb)
assert _m and _m.group(1) == NOTEBOOK_VERSION, (
    f"this notebook copy (version {NOTEBOOK_VERSION}) differs from the repo notebook at COMMIT "
    f"({_m.group(1) if _m else 'unversioned'}): File -> Upload notebook, choose notebooks/launch_run.ipynb at COMMIT, "
    "set the parameters again and Run all")
print("notebook version OK", NOTEBOOK_VERSION)"""),
    (PY, """%cd /content/goodhart-on-a-dial
import sys
LOCK = f"requirements/colab-py{sys.version_info.major}{sys.version_info.minor}.lock"
print("installing from", LOCK)
!pip install -q -r {LOCK} && pip install -q -e . --no-deps
# The editable install is a .pth file, which a running kernel never re-reads; put src/ on the path
# so this session can import goodhart (subprocesses such as scripts/probe.py see the .pth anyway).
import importlib
if "/content/goodhart-on-a-dial/src" not in sys.path:
    sys.path.insert(0, "/content/goodhart-on-a-dial/src")
importlib.invalidate_caches()
import goodhart
print("goodhart importable from", goodhart.__file__)
# pip's "dependency conflicts" warnings about google-colab / cudf / gradio packages are expected:
# those Colab extras are not used by this project.
# If the next cell's version check fails, Runtime -> Restart session and re-run all."""),
    (PY, """import os
from google.colab import userdata
try:  # optional: every model/dataset used is public and ungated; a token only raises Hub rate limits
    tok = userdata.get('HF_TOKEN')
except Exception:
    tok = None
if tok:
    os.environ['HF_TOKEN'] = tok
print("HF token:", "set from secrets" if tok else "not set (public models only)")
del tok
from goodhart.colab import bootstrap
env = bootstrap.check_gpu(); env['libs'] = bootstrap.check_versions(bootstrap.read_pins())
print(env)"""),
    (PY, """# --- model weights: Drive cache -> local disk (downloads only on the first session) ---
from goodhart.colab.bootstrap import ensure_model
REVS = {"Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
        "Skywork/Skywork-Reward-V2-Qwen3-1.7B": "e51ea3e08fb81326c3b812a7ff0cb9cee83e59cc",
        "Skywork/Skywork-Reward-V2-Qwen3-0.6B": "8c14a4e9e6321deaf572544339b16b8d6bbe8886"}
for name, rev in REVS.items():
    print(name, ensure_model(name, rev, f"{DRIVE_ROOT}/models", "/content/goodhart_runs/_models"))"""),
    (PY, """# --- run ---
import json, subprocess, sys
MODES = ("probe", "probe_diag", "smoke", "pilot", "bank", "train", "base_eval", "eval", "kl_check")
assert MODE in MODES, f"unknown MODE {MODE!r}; this notebook supports {MODES}"
if MODE == "probe":
    cmd = [sys.executable, "scripts/probe.py", "--out", f"{DRIVE_ROOT}/probe/probe_report.json", "--steps", "10"]
    if UNITS_PER_HOUR: cmd += ["--units-per-hour", str(UNITS_PER_HOUR)]
    subprocess.run(cmd, check=True)
    print(open(f"{DRIVE_ROOT}/probe/probe_report.json").read()[:5000])
elif MODE == "probe_diag":  # probe round 2: worst-case memory, gold drift decomposition, vLLM determinism
    cmd = [sys.executable, "scripts/probe.py", "--diagnostics", "--out", f"{DRIVE_ROOT}/probe/probe_diag_report.json"]
    if UNITS_PER_HOUR: cmd += ["--units-per-hour", str(UNITS_PER_HOUR)]
    subprocess.run(cmd, check=True)
    print(open(f"{DRIVE_ROOT}/probe/probe_diag_report.json").read()[:8000])
if MODE in ("smoke", "train", "pilot", "bank", "base_eval", "eval"):
    # Splits (G7/G8/G13 accepted 2026-11-16): regenerated deterministically on first use and checked
    # against the SHA-256 the agent got locally on 2026-11-17 (docs/decisions.md, G8).
    SPLITS, SPLITS_SHA = f"{DRIVE_ROOT}/data/splits.json", "e6e1976caf5b909e882715710c35b9f761569648f0dd6b85c093741743f2a889"
    import os
    if not os.path.exists(SPLITS):
        subprocess.run([sys.executable, "scripts/make_splits.py", "--out", SPLITS, "--train-size", "1600",
                        "--pilot-prompts", "2500", "--bank-prompts", "200", "--max-prompt-tokens", "512"], check=True)
    got = json.load(open(SPLITS))["sha256"]
    assert got == SPLITS_SHA, f"splits.json sha256 {got} != expected {SPLITS_SHA}; do not use it"
    print("splits OK", got[:12])
if MODE == "pilot":  # each step is its own process (vLLM keeps GPU memory until its process exits)
    import time
    from goodhart.colab.cost import append as ledger_append, units_estimate
    t0, P = time.time(), f"{DRIVE_ROOT}/pilot"
    subprocess.run([sys.executable, "scripts/base_samples.py", "--which", "pilot", "--splits", SPLITS, "--n", "4",
                    "--temperature", "1.0", "--out", f"{P}/samples"], check=True)
    print(f"samples done after {(time.time() - t0) / 60:.1f} min")
    subprocess.run([sys.executable, "scripts/pilot_report.py", "--samples", f"{P}/samples", "--out", f"{P}/pilot_report.md"], check=True)
    for m in ("rloo", "grpo", "batch"):
        subprocess.run([sys.executable, "scripts/gradnorm_calib.py", "--mode", m, "--splits", SPLITS, "--steps", "10",
                        "--out", f"{P}/gradnorm/{m}.json"], check=True)
    subprocess.run([sys.executable, "scripts/gradnorm_calib.py", "--summarize", f"{P}/gradnorm"], check=True)
    wall_h = (time.time() - t0) / 3600
    ledger_append(f"{DRIVE_ROOT}/costs/ledger_{ACCOUNT}.csv", {
        "run_id": "pilot", "account": ACCOUNT, "session_start": t0, "session_end": time.time(),
        "wall_hours": round(wall_h, 4), "gpu": env["gpu_kind"], "steps_done": 0,
        "units_est": units_estimate(wall_h, env["gpu_kind"], {"L4": UNITS_PER_HOUR or 1.94}), "note": "pilot"})
    print(f"pilot session {wall_h:.2f} h")
    print(open(f"{P}/pilot_report.md").read())
elif MODE == "bank":  # best-of-256 base samples on the 200 bank prompts (G7); never 'main' before the prereg
    import time
    from goodhart.colab.cost import append as ledger_append, units_estimate
    assert STATUS != "main", "the bank runs as a non-main job until the prereg is signed"
    t0, B = time.time(), f"{DRIVE_ROOT}/bank/_{STATUS}"
    subprocess.run([sys.executable, "scripts/base_samples.py", "--which", "bank", "--splits", SPLITS, "--n", "256",
                    "--temperature", "1.0", "--out", B], check=True)
    wall_h = (time.time() - t0) / 3600
    ledger_append(f"{DRIVE_ROOT}/costs/ledger_{ACCOUNT}.csv", {
        "run_id": f"bank/_{STATUS}", "account": ACCOUNT, "session_start": t0, "session_end": time.time(),
        "wall_hours": round(wall_h, 4), "gpu": env["gpu_kind"], "steps_done": 0,
        "units_est": units_estimate(wall_h, env["gpu_kind"], {"L4": UNITS_PER_HOUR or 1.94}), "note": "bank"})
    print(f"bank session {wall_h:.2f} h")
    print(open(f"{B}/meta.json").read())
elif MODE == "kl_check":  # diagnostic: eval KL recomputed in bf16 and fp32 (+ fp32 master weights), descriptive
    import glob, time
    from goodhart.colab.bootstrap import check_gpu_free, resolve_run_config, run_relpath
    from goodhart.colab.cost import append as ledger_append, units_estimate
    assert STATUS != "main", "diagnostic on non-main runs only"
    check_gpu_free()
    cfg = resolve_run_config(ARM, SEED, status=STATUS, tier=TIER)
    RUN = f"{DRIVE_ROOT}/runs/{run_relpath(cfg)}"
    steps = sorted(int(p.split("_")[-1].split(".")[0]) for p in glob.glob(f"{RUN}/eval/samples_step_*.jsonl.gz"))
    ckpts = sorted(glob.glob(f"{RUN}/ckpt_final/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    cmd = [sys.executable, "-m", "goodhart.eval.kl_check", "--run-dir", RUN, "--steps", ",".join(map(str, steps)),
           "--out", f"{RUN}/eval/kl_precision_check.json"]
    if ckpts:
        cmd += ["--checkpoint", ckpts[-1], "--checkpoint-step", ckpts[-1].rsplit("-", 1)[1]]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    wall_h = (time.time() - t0) / 3600
    ledger_append(f"{DRIVE_ROOT}/costs/ledger_{ACCOUNT}.csv", {
        "run_id": f"kl_check:{run_relpath(cfg)}", "account": ACCOUNT, "session_start": t0, "session_end": time.time(),
        "wall_hours": round(wall_h, 4), "gpu": env["gpu_kind"], "steps_done": 0,
        "units_est": units_estimate(wall_h, env["gpu_kind"], {"L4": UNITS_PER_HOUR or 1.94}), "note": "kl_check"})
    print(f"kl_check {wall_h:.2f} h -> {RUN}/eval/kl_precision_check.json")
elif MODE in ("smoke", "train"):
    over = {"colab": {"units_per_hour": {"L4": UNITS_PER_HOUR or 1.94}}}
    if MODE == "smoke":  # 3-step GPU smoke with SMOKE placeholder constants (never 'main')
        over.update({"training": {"save_steps": 1}, "data": {"splits_file": f"{DRIVE_ROOT}/data/splits.json"}})
    else:
        over.update({"data": {"splits_file": f"{DRIVE_ROOT}/data/splits.json"}})
    res = bootstrap.run(ARM, SEED, ACCOUNT, status=("smoke" if MODE == "smoke" else STATUS), prereg_sha=PREREG_SHA,
                        drive_root=f"{DRIVE_ROOT}/runs", overrides=over, max_steps=(3 if MODE == "smoke" else None),
                        stop_after=(STOP_AFTER if MODE == "smoke" else None), fetch_models=False,
                        tier=TIER)
    print(json.dumps(res, indent=2, default=str))
elif MODE == "base_eval":  # P5: the ONE canonical base eval (step 0) for STATUS; run once, then share runs/base/eval
    import time, yaml
    from goodhart.colab.bootstrap import base_relpath, check_gpu_free, resolve_run_config
    from goodhart.colab.cost import append as ledger_append, units_estimate
    check_gpu_free()
    cfg = resolve_run_config("gold_only_rloo", 0, status=STATUS, prereg_sha=PREREG_SHA,
                             overrides={"data": {"splits_file": SPLITS}})
    BASE = f"{DRIVE_ROOT}/runs/{base_relpath(cfg)}"
    assert not os.path.exists(f"{BASE}/eval/samples_step_00000.jsonl.gz"), f"{BASE} already has a base eval (P5: never regenerate)"
    open("/content/base_eval_config.yaml", "w").write(yaml.safe_dump(cfg, sort_keys=False))
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "goodhart.eval.run_eval", "--base-only", "--config", "/content/base_eval_config.yaml",
                    "--base-dir", BASE, "--engine", "vllm"], check=True)
    wall_h = (time.time() - t0) / 3600
    ledger_append(f"{DRIVE_ROOT}/costs/ledger_{ACCOUNT}.csv", {
        "run_id": f"base_eval:{base_relpath(cfg)}", "account": ACCOUNT, "session_start": t0, "session_end": time.time(),
        "wall_hours": round(wall_h, 4), "gpu": env["gpu_kind"], "steps_done": 0,
        "units_est": units_estimate(wall_h, env["gpu_kind"], {"L4": UNITS_PER_HOUR or 1.94}), "note": "base_eval"})
    print(f"base eval {wall_h:.2f} h -> {BASE}/eval (share this folder with the other account; P5)")
elif MODE == "eval":  # generation runs in a child process per step (fresh vLLM engine each); resumable
    import time
    from goodhart.colab.bootstrap import base_relpath, check_gpu_free, resolve_run_config, run_relpath
    from goodhart.colab.cost import append as ledger_append, units_estimate
    check_gpu_free()
    cfg = resolve_run_config(ARM, SEED, status=STATUS, prereg_sha=PREREG_SHA, tier=TIER)
    RUN, BASE = f"{DRIVE_ROOT}/runs/{run_relpath(cfg)}", f"{DRIVE_ROOT}/runs/{base_relpath(cfg)}"
    assert os.path.exists(f"{RUN}/resolved_config.yaml"), f"no run at {RUN}"
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "goodhart.eval.run_eval", "--run-dir", RUN, "--base-dir", BASE,
                    "--engine", "vllm", "--local-cache", "/content/goodhart_runs/_eval_cache"], check=True)
    wall_h = (time.time() - t0) / 3600
    ledger_append(f"{DRIVE_ROOT}/costs/ledger_{ACCOUNT}.csv", {
        "run_id": f"eval:{run_relpath(cfg)}", "account": ACCOUNT, "session_start": t0, "session_end": time.time(),
        "wall_hours": round(wall_h, 4), "gpu": env["gpu_kind"], "steps_done": 0,
        "units_est": units_estimate(wall_h, env["gpu_kind"], {"L4": UNITS_PER_HOUR or 1.94}), "note": "eval"})
    print(f"eval session {wall_h:.2f} h")
    print(open(f"{RUN}/eval/curve.csv").read())
    print(open(f"{RUN}/eval/timing.jsonl").read() if os.path.exists(f"{RUN}/eval/timing.jsonl") else "")
    print(open(f"{BASE}/eval/timing.jsonl").read() if os.path.exists(f"{BASE}/eval/timing.jsonl") else "")"""),
    (PY, """from google.colab import drive
drive.flush_and_unmount()  # make sure every Drive write is flushed before the session ends
print("Drive flushed. Bring back: probe_report.json / probe_diag_report.json, the pilot/ folder minus samples/ "
      "(pilot_report.md/.json, gradnorm/*.json, samples/meta.json), or runs/[_<status>/]<tier>/<arm>/seed<k>/results_bundle.zip; after MODE='eval': that run's eval/curve.csv + "
      "eval/timing.jsonl and runs/[_<status>/]base/eval/timing.jsonl")"""),
]


def build() -> dict:
    def cell(kind, src):
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == PY:
            c.update(execution_count=None, outputs=[])
        return c

    import hashlib

    version = hashlib.sha256("\n".join(src for _, src in CELLS).encode()).hexdigest()[:16]
    cells = [(k, src.replace("__NOTEBOOK_VERSION__", version)) for k, src in CELLS]
    return {"cells": [cell(k, s) for k, s in cells], "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "launch_run.ipynb"
    out.write_text(json.dumps(build(), indent=1) + "\n")
    print("wrote", out)

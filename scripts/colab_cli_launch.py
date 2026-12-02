"""Launch one launch-notebook job on a Colab CLI session from this machine (Aniket's account).

    python scripts/colab_cli_launch.py --session goodhart --mode train --arm marker_fast_rloo --seed 1 \
        --status main --commit <40-hex> --prereg-sha <40-hex> --units-per-hour 2.33

Steps: check the job against configs/registry.yaml (main runs: the row must exist, belong to --account,
and the registry must be ``confirmed``) -> ``git bundle`` of this repo (must contain --commit) -> upload to
``/content/goodhart.bundle`` -> ``colab restart-kernel`` (vLLM never frees GPU memory inside a kernel, so
every job starts in a fresh kernel; the VM and its Drive mount stay) -> ``colab exec -f
scripts/colab_cli_job.py --timeout 0`` with the parameters as JSON. Output is tee'd to
``--log-dir/<timestamp>_<mode>_<arm>_seed<k>.log``. Exit status 0 only if the job printed its DONE line.

Prerequisites (human, once): ``colab`` signed in; the session exists (``colab new -s goodhart --gpu L4``)
and Drive is mounted on it (``colab drivemount -s goodhart``). No credential is sent to the VM.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

COLAB = os.environ.get("COLAB_CLI", str(Path.home() / ".venvs" / "colab-cli" / "bin" / "colab"))
DONE = "[colab_cli_job] DONE"
STATUS_DIR = "/content/colab_cli_job_status"
LOST_GRACE_S = 15.0  # after the CLI reports a lost websocket, kill it if it has not exited by then
MODES = ("probe", "probe_diag", "smoke", "pilot", "bank", "train", "base_eval", "eval", "kl_check")


def check_registry(arm: str, seed: int, tier: str | None, account: str, status: str, mode: str) -> str:
    from goodhart.colab.registry import assignment_for, registry_status

    reg = REPO / "configs" / "registry.yaml"
    if status != "main" or mode not in ("train", "eval", "kl_check"):
        return "not a main run: registry not enforced"
    if registry_status(reg) != "confirmed":
        raise SystemExit("registry is not confirmed: no main runs")
    a = assignment_for(reg, arm, seed, tier=tier)
    if a.account != account:
        raise SystemExit(f"{a.run_id} belongs to {a.account!r}, not {account!r}")
    return a.run_id


def make_bundle(commit: str, out: Path) -> None:
    subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"], check=True)
    subprocess.run(["git", "-C", str(REPO), "bundle", "create", "-q", str(out), "--all"], check=True)
    subprocess.run(["git", "bundle", "verify", "-q", str(out)], check=True, capture_output=True)


GONE_MARKERS = ("Endpoint not found (HTTP 404)", "not found on server", "No active sessions found")


def session_gone(text: str) -> bool:
    """The CLI's own messages when the runtime no longer exists (e.g. Colab's 24 h runtime limit)."""
    return any(m in text for m in GONE_MARKERS) or ("Session '" in text and "' not found" in text)


def read_status(session: str, job_id: str) -> dict | None:
    """The job's VM-side status JSON, or None if unreadable right now (ssh hiccup, file not yet written)."""
    r = subprocess.run([COLAB, "ssh", "-s", session, "--", "cat", "--", f"{STATUS_DIR}/{job_id}.json"],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if session_gone(r.stdout + r.stderr):
        return {"status": "session_lost"}
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def wait_for_status(read, say=print, interval: float = 120.0, max_hours: float = 6.0, sleep=time.sleep,
                    start_grace_polls: int = 5) -> dict:
    """Poll ``read()`` until the status is final ("done"/"error"); unreadable polls are retried.
    If no status file has ever been seen after ``start_grace_polls`` polls, the job never started (the websocket
    dropped before the code ran): returns "never_started". Gives up after ``max_hours`` with "unknown"."""
    deadline = time.monotonic() + max_hours * 3600
    misses = 0
    seen = False
    polls = 0
    while time.monotonic() < deadline:
        st = read()
        polls += 1
        seen = seen or st is not None
        if st and st.get("status") in ("done", "error", "session_lost"):
            return st
        if not seen and polls >= start_grace_polls:
            return {"status": "never_started"}
        misses = misses + 1 if st is None else 0
        if misses and misses % 5 == 0:
            say(f"[launch] status unreadable {misses} polls in a row")
        sleep(interval)
    return {"status": "unknown"}


def wait_kernel_ready(session: str, say=print, tries: int = 20, pause: float = 10.0, settle: float = 45.0,
                      need: int = 2) -> bool:
    """After a kernel restart, wait until the kernel executes a trivial cell ``need`` times in a row before
    sending the job. Measured 2026-12-02: a restarted kernel can take ~4 min to answer, and sending the job
    before that drops the websocket before any job code runs."""
    time.sleep(settle)
    ok = 0
    for i in range(tries):
        try:  # hard wall-clock limit: a probe once hung > 8 min although the CLI's --timeout was 60 s
            r = subprocess.run([COLAB, "exec", "-s", session, "--timeout", "60"], input='print("kernel-ready")',
                               capture_output=True, text=True, timeout=90)
            if "kernel-ready" in r.stdout:
                ok += 1
                if ok >= need:
                    return True
                continue
        except subprocess.TimeoutExpired:
            say("[launch] readiness probe timed out")
        ok = 0
        say(f"[launch] kernel not ready (try {i + 1}/{tries})")
        time.sleep(pause)
    return False


def run_exec(session: str, params: dict, job_id: str, log, say) -> tuple[bool, str]:
    """Run the job once; returns (done, status). On a dropped websocket, the VM status file decides."""
    cmd = [COLAB, "exec", "-s", session, "-f", str(REPO / "scripts" / "colab_cli_job.py"), "--timeout", "0",
           "--env", f"GOODHART_PARAMS={json.dumps(params)}", "--env", f"GOODHART_JOB_ID={job_id}"]
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    done = False
    lost_at: list[float] = []
    assert proc.stdout is not None

    def reaper() -> None:  # the CLI sometimes prints "Connection was lost." and then never exits
        while proc.poll() is None:
            if lost_at and time.monotonic() - lost_at[0] > LOST_GRACE_S:
                proc.kill()
                return
            time.sleep(1)

    threading.Thread(target=reaper, daemon=True).start()
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
        done = done or line.startswith(DONE)
        if not lost_at and "Connection was lost" in line:
            lost_at.append(time.monotonic())
    rc = proc.wait()
    say(f"[launch] exec exit={rc} done={done}")
    if done:
        return True, "done"
    # The websocket can drop while the remote kernel keeps running the job; the job's own VM-side
    # status file is the ground truth. Poll it until the job is no longer "running".
    say(f"[launch] no DONE line; polling VM status for job {job_id}")
    st = wait_for_status(lambda: read_status(session, job_id), say=say)
    say(f"[launch] VM status={st.get('status')} {st.get('error', '')}")
    return st.get("status") == "done", str(st.get("status"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--arm", default="gold_only_rloo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tier", default=None)
    ap.add_argument("--account", default="aniket")
    ap.add_argument("--status", required=True, choices=("probe", "smoke", "dev", "main"))
    ap.add_argument("--commit", required=True)
    ap.add_argument("--prereg-sha", default=None)
    ap.add_argument("--units-per-hour", type=float, default=None)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--log-dir", default=str(Path.home() / "goodhart_cli_logs"))
    ap.add_argument("--no-restart", action="store_true", help="skip the kernel restart (first job on a new VM)")
    a = ap.parse_args()
    if a.status == "main" and not a.prereg_sha:
        raise SystemExit("main runs need --prereg-sha")
    run_id = check_registry(a.arm, a.seed, a.tier, a.account, a.status, a.mode)

    params = {"MODE": a.mode, "ARM": a.arm, "SEED": a.seed, "TIER": a.tier, "ACCOUNT": a.account,
              "STATUS": a.status, "COMMIT": a.commit, "PREREG_SHA": a.prereg_sha,
              "UNITS_PER_HOUR": a.units_per_hour, "STOP_AFTER": a.stop_after}
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    log_path = log_dir / f"{stamp}_{a.mode}_{a.arm}_seed{a.seed}.log"

    with tempfile.TemporaryDirectory() as td, open(log_path, "w") as log:
        def say(msg: str) -> None:
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

        say(f"[launch] {stamp} session={a.session} run={run_id} params={json.dumps(params)}")
        bundle = Path(td) / "goodhart.bundle"
        make_bundle(a.commit, bundle)
        say(f"[launch] bundle {bundle.stat().st_size} bytes")
        subprocess.run([COLAB, "upload", "-s", a.session, str(bundle), "/content/goodhart.bundle"],
                       check=True, stdin=subprocess.DEVNULL)
        if not a.no_restart:
            subprocess.run([COLAB, "restart-kernel", "-s", a.session], check=True, stdin=subprocess.DEVNULL)
            say("[launch] kernel restarted")
        if not wait_kernel_ready(a.session, say=say):
            raise SystemExit("kernel did not answer after the restart")
        job_id = f"{stamp}_{a.mode}_{a.arm}_seed{a.seed}"
        done = False
        for attempt in (1, 2):  # a second try only if the first never started (nothing ran on the VM)
            done, status = run_exec(a.session, params, job_id, log, say)
            say(f"[launch] exec try {attempt}: status={status} done={done} log={log_path}")
            if status != "never_started":
                break
            wait_kernel_ready(a.session, say=say)
    if not done:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""The Colab-CLI job driver runs the repo notebook's own cells with exactly four substitutions."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHA = "0edf1ef543ab38fe587adc07c837a8bfdc8eff2e"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _nb():
    return json.loads((ROOT / "notebooks" / "launch_run.ipynb").read_text())


PARAMS = {"MODE": "train", "ARM": "marker_fast_rloo", "SEED": 1, "ACCOUNT": "aniket", "STATUS": "main",
          "COMMIT": SHA, "PREREG_SHA": "917cfec69b91e1ecc586608dc10b59c6809fbe91", "UNITS_PER_HOUR": 2.33}


def test_cells_substitute_only_colab_ui_parts():
    job = _mod("colab_cli_job")
    nb = _nb()
    cells = job.job_cells(nb, PARAMS)
    srcs = [s for _, s in cells]
    joined = "\n".join(srcs)
    assert "userdata" not in joined and "google.colab" not in joined and "x-access-token" not in joined
    assert "flush_and_unmount" not in joined
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    # every other notebook cell is passed through verbatim, in order
    passthrough = [c for c in code[1:] if not any(k in c for k in ("drive.mount(", "x-access-token",
                                                                     "userdata.get('HF_TOKEN')", "flush_and_unmount"))]
    assert [s for s in srcs if s in passthrough] == passthrough
    assert any("# --- run ---" in s for s in srcs)
    # the HF cell keeps its GPU/version checks
    assert any("bootstrap.check_gpu()" in s for s in srcs)
    assert len(srcs) == len(code) - 1  # one cell (unmount) dropped


def test_params_cell_is_exact():
    job = _mod("colab_cli_job")
    nb = _nb()
    src = job.job_cells(nb, PARAMS)[0][1]
    ns: dict = {}
    exec(src, ns)
    assert ns["MODE"] == "train" and ns["ARM"] == "marker_fast_rloo" and ns["SEED"] == 1
    assert ns["TIER"] is None and ns["STOP_AFTER"] is None and ns["COMMIT"] == SHA
    assert ns["DRIVE_ROOT"] == "/content/drive/MyDrive/goodhart"
    first = "".join(next(c for c in nb["cells"] if c["cell_type"] == "code")["source"])
    assert f'NOTEBOOK_VERSION = "{ns["NOTEBOOK_VERSION"]}"' in first


@pytest.mark.parametrize("bad", [{"COMMIT": "abc"}, {"BOGUS": 1}])
def test_params_rejected(bad):
    job = _mod("colab_cli_job")
    with pytest.raises(ValueError):
        job.job_cells(_nb(), {**PARAMS, **bad})


def test_unexpected_layout_raises():
    job = _mod("colab_cli_job")
    nb = _nb()
    extra = copy.deepcopy(nb)
    extra["cells"].append({"cell_type": "code", "source": ["from google.colab import files\n"], "metadata": {},
                           "outputs": [], "execution_count": None})
    with pytest.raises(ValueError, match="unhandled Colab-only"):
        job.job_cells(extra, PARAMS)
    no_mount = copy.deepcopy(nb)
    no_mount["cells"] = [c for c in no_mount["cells"] if "drive.mount(" not in "".join(c["source"])]
    with pytest.raises(ValueError, match="exactly one"):
        job.job_cells(no_mount, PARAMS)


def test_launcher_registry_guard():
    la = _mod("colab_cli_launch")
    assert la.check_registry("marker_fast_rloo", 1, None, "aniket", "main", "train") == "tier1/marker_fast_rloo/seed1"
    with pytest.raises(SystemExit):
        la.check_registry("marker_fast_rloo", 0, None, "aniket", "main", "train")  # Siddharth's seed
    with pytest.raises(KeyError):
        la.check_registry("marker_fast_rloo", 99, None, "aniket", "main", "train")
    assert "not enforced" in la.check_registry("gold_only_rloo", 0, None, "aniket", "smoke", "smoke")


def test_wait_for_status_survives_unreadable_polls():
    la = _mod("colab_cli_launch")
    seq = iter([None, {"status": "running"}, None, {"status": "done"}])
    st = la.wait_for_status(lambda: next(seq), say=lambda m: None, interval=0, sleep=lambda s: None)
    assert st["status"] == "done"
    seq2 = iter([{"status": "running"}, {"status": "error", "error": "RuntimeError('x')"}])
    assert la.wait_for_status(lambda: next(seq2), say=lambda m: None, interval=0, sleep=lambda s: None)["status"] == "error"
    assert la.wait_for_status(lambda: {"status": "running"}, say=lambda m: None, interval=0, max_hours=0,
                              sleep=lambda s: None)["status"] == "unknown"
    # no status file ever: the job never started
    assert la.wait_for_status(lambda: None, say=lambda m: None, interval=0, sleep=lambda s: None,
                              start_grace_polls=3)["status"] == "never_started"
    # once seen, later unreadable polls are retried, not "never_started"
    seq3 = iter([{"status": "running"}] + [None] * 10 + [{"status": "done"}])
    assert la.wait_for_status(lambda: next(seq3), say=lambda m: None, interval=0, sleep=lambda s: None,
                              start_grace_polls=3)["status"] == "done"


def test_job_writes_status_file(tmp_path, monkeypatch):
    job = _mod("colab_cli_job")
    monkeypatch.setattr(job, "STATUS_DIR", str(tmp_path))
    job.write_status("j1", "running")
    job.write_status("j1", "error", error="boom")
    d = json.loads((tmp_path / "j1.json").read_text())
    assert d["status"] == "error" and d["error"] == "boom" and d["job_id"] == "j1"


def test_session_lost_is_final():
    la = _mod("colab_cli_launch")
    assert la.session_gone("[colab] Endpoint not found (HTTP 404): this runtime does not expose the /colab/ssh endpoint.")
    assert la.session_gone("[colab] Session 'goodhart' not found.")
    assert not la.session_gone('{"job_id": "x", "status": "running"}')
    seq = iter([{"status": "running"}, {"status": "session_lost"}])
    assert la.wait_for_status(lambda: next(seq), say=lambda m: None, interval=0,
                              sleep=lambda s: None)["status"] == "session_lost"


def test_run_exec_kills_cli_hung_after_lost_connection(tmp_path, monkeypatch):
    la = _mod("colab_cli_launch")
    fake = tmp_path / "fake_colab.py"
    fake.write_text("import sys, time\nprint('RuntimeError: Connection was lost.', flush=True)\ntime.sleep(600)\n")
    import subprocess as _sp
    import sys as _sys
    real_popen = _sp.Popen
    monkeypatch.setattr(la.subprocess, "Popen", lambda cmd, **kw: real_popen([_sys.executable, str(fake)], **kw))
    monkeypatch.setattr(la, "LOST_GRACE_S", 0.5)
    monkeypatch.setattr(la, "wait_for_status", lambda read, say=print: {"status": "never_started"})
    import io
    import time
    t0 = time.monotonic()
    done, status = la.run_exec("s", {}, "j", io.StringIO(), lambda m: None)
    assert (done, status) == (False, "never_started")
    assert time.monotonic() - t0 < 20

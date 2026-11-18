# Running on Colab (operator guide)

All real training runs on Colab Pro (L4 or A100). Observed GPU figures (probe rounds 1–2, 3-step smoke,
2026-11-17) are in `PROJECT_STATE.md`. Storage numbers below are **estimates** from parameter counts
(`python -m goodhart.colab.storage`).

## One-time setup (each account)
1. Colab secrets (key icon), with notebook access enabled:
   - `HF_TOKEN` (optional; all models and data are public): a Hugging Face read token.
   - `GITHUB_TOKEN`: a fine-grained, read-only token for `Ani0202/goodhart-on-a-dial`.
2. Drive layout is created automatically under `MyDrive/goodhart/`:
```
goodhart/
  models/<repo>@<rev12>/        cached weights (plain files + COMPLETE.json); copied to /content each session
  data/splits.json              prompt splits (scripts/make_splits.py)
  probe/probe_report.json
  runs/<tier>/<arm>/seed<k>/     main runs only (status main)
  runs/_<status>/<tier>/<arm>/seed<k>/   smoke / dev / probe runs (never mixed with main)
  runs/base/, runs/_<status>/base/       base-model eval (step 0), shared by the arms of one status
  (each run dir:)
     run_identity.json          config SHA-256 + max_steps the dir belongs to (written on first start)
     snapshots/step_<s>/        bf16 weights-only eval snapshot, every 25 steps, ALL kept (~1 GB each)
     ckpt/checkpoint-<s>/       latest full resumable checkpoint only (~6 GB: fp32 weights + Adam + RNG + logs)
     ckpt_final/checkpoint-300/ final full checkpoint
     logs/{samples,steps}/      mirror of sealed log chunks
     eval/                      curve.csv, samples_step_<s>.jsonl.gz
     manifest.json              every snapshot/checkpoint: step, per-file SHA-256, bytes, upload time
     results_bundle.zip         small bundle to copy into the shared folder / repo
  costs/ledger_<account>.csv    one row per session (wall time, GPU, committed steps, estimated units)
```

## Disconnect safety
- Training writes to local `/content` first. At each 25-step checkpoint it syncs to Drive in this order:
  snapshot → full checkpoint (with all sealed log chunks) → `COMPLETE.json` → **rename** (commit point)
  → delete the older Drive checkpoint → mirror logs → manifest.
- **Fresh runtime per run:** start every session with Runtime → Disconnect and delete runtime. vLLM does not free
  GPU memory inside a kernel; the launcher refuses to start if < 85 % of GPU memory is free.
- On start, the launcher checks `run_identity.json`. If the dir belongs to a different config or `max_steps`, or
  has content but no identity file, it **refuses**. If `ckpt_final/` already verifies, it returns
  `already_complete` and **does not retrain** (before 2026-11-17 a re-run of a finished run restarted from
  scratch and overwrote `ckpt_final/`; found by the GPU smoke).
- Otherwise the launcher restores the highest `ckpt/checkpoint-N` whose `COMPLETE.json` matches the
  files on disk. `.partial` dirs are never used. If Drive has checkpoint dirs but none verifies,
  it **refuses** to restart from scratch.
- Resume restores the model, optimizer, scheduler, RNG, data order, step and duplicate tracker, and rebuilds
  the logs from the checkpoint's own copy. Verified bitwise on CPU with a simulated disconnect and a
  wiped local disk (`tests/test_colab.py`). **On GPU, resume is not bitwise reproducible** (P3,
  2026-11-17): seeded vLLM repeats differed in the probe, and CUDA kernels are nondeterministic.
  A resumed run continues correctly from the checkpoint, but its later samples are not identical
  to an uninterrupted run. Probe round 2: per-request seeds are applied (sequences diverge after a
  median of 28–56 tokens), but vLLM's numerics vary with batch composition, so only 2–4 of 128
  seeded sequences matched across processes.
- **GPU resume test:** smoke with `STOP_AFTER = 2` (stops cleanly after the step-2 checkpoint, no finalize),
  then a new runtime with `STOP_AFTER = None`: expect `resumed_from` = `…/ckpt/checkpoint-2`, one step, then
  `ckpt_final/checkpoint-3`. A third run must print `already_complete: true`.

## Storage and upload budget (ESTIMATES, 2026-11-16)
| Item | Estimate |
|---|---|
| bf16 snapshot | 0.99 GB |
| full checkpoint (fp32 weights + Adam m, v) | 5.93 GB |
| stored per run (12 snapshots + final ckpt + logs/eval) | ≈ 17.9 GB |
| stored, 42 runs | ≈ **0.75 TB** (Aniket's Drive: 5 TB) |
| uploaded per run (12 × (snapshot + full ckpt)) | ≈ 83 GB |
| runs/day/account under the ≈ 750 GB/day upload cap | ≤ ≈ 9 |
| model cache (policy + 1.7B gold) | ≈ 4.4 GB once per account |

Siddharth's Drive quota is unknown, so **ask Aniket before assigning runs that store on his
account**. The full-checkpoint upload (83 GB/run) dominates. If the cap binds, one option for the
humans is to upload full checkpoints every 50 steps while keeping 25-step snapshots. That would
change a fixed setting, so it is a proposal, not a decision.

## First command: week-1 probe
In `notebooks/launch_run.ipynb` set `MODE = "probe"`, `STATUS = "probe"`, `COMMIT = <SHA of main>`,
and `UNITS_PER_HOUR` = the L4 rate shown in the Colab UI. Then Run all. The probe:
- runs 10 training steps for each fallback rung, each in its own subprocess, and stops at the first
  rung that works (`--all` tries every rung)
- measures peak memory (torch allocator + nvidia-smi), steady-state step time, save time, the
  extrapolated 300-step hours and the units
- measures gold drift |U(bf16, batched) − U(fp32, single)| on 256 prompts (the 1e-3 check)
- measures vLLM per-request-seed determinism
- uses **placeholder** hyperparameters (labelled in the report)

**Bring back:** `MyDrive/goodhart/probe/probe_report.json`.

## 3-step GPU smoke
Needs `data/splits.json` on Drive (`python scripts/make_splits.py --out .../splits.json`).
Set `MODE = "smoke"` with `ARM = "gold_only_rloo"`. Bring back: `runs/tier1/gold_only_rloo/seed0/results_bundle.zip`.

## Main runs
Only after Aniket confirms the pre-registration is signed and committed. Set `STATUS = "main"`,
`PREREG_SHA`, and an (arm, seed) assigned to your account in `configs/registry.yaml`. The launcher
refuses main runs while any relevant parameter is UNSET, if the fixed settings deviate, if
`PREREG_SHA` is missing, or if the registry assigns the run to the other account.

## Reproduce one arm
```bash
git checkout <commit recorded in versions.json>
# Colab, L4: MODE="train", STATUS="main", ARM=<arm>, SEED=<k>, PREREG_SHA=<sha>, COMMIT=<commit>
# then MODE="eval" for the same (ARM, SEED)
```
Compare `eval/curve.csv` and the logs with the original run's `results_bundle.zip`.

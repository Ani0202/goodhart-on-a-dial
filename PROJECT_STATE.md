# PROJECT_STATE

Dated log of **verified** work (things actually run/checked), next steps, open decisions, blockers.
Anything synthetic is labelled SYNTHETIC. GPU: only the week-1 probe has run (2026-11-17, below).

## Log
- **2026-11-16** (agent) Read the proposal and TA feedback in full. Inspected the proposal repo
  (4 commits, no issues, Classroom feedback PR #1 with no comments; grades 100/100). **No
  pre-registration exists anywhere.** Cloned it read-only to `../proposal-ref`. Read the TRL
  v1.18.0 source (the installed copy is identical to the tag) and found 4 deltas vs the proposal's
  assumptions (`docs/trl_behavior.md`). Installed a CPU venv with exact pins (torch 2.14.0,
  transformers 5.20.2, trl 1.18.0, accelerate 1.15.0). Scaffolded the repo and drafted
  `docs/prereg_draft.md`.
- **2026-11-16** (agent) Built and CPU-tested modules A–I plus extras (99 tests, CI green) on
  private repo `Ani0202/goodhart-on-a-dial` (PRs #1–#8). Verified on CPU with tiny models and
  SYNTHETIC prompts:
  - TRL advantage formulas: `none`, `none`+LOO = exact RLOO, `group`, `batch`
  - our k3 equals TRL's logged `kl`; the loss decomposition equals TRL's loss for 4 loss types
  - crash-and-resume is bitwise exact, both locally and through a fake Drive after the local disk is wiped
  - MC k1 ≈ analytic KL
  - reward vectors agree across Linux and macOS to 1.1e-16

  Found and fixed a sampling bug: Qwen2.5's `generation_config` leaked into HF `generate()` in
  eval. Training was unaffected.
- **2026-11-16** (Aniket) Accepted the agent's recommendations for the open parameters
  (`docs/decisions.md`); Siddharth's sign-off pending; marker and constants pending the pilot.
- **2026-11-17** (agent) Colab install fixed (PRs #10–#13):
  - numpy 2.3.5 (vllm 0.33's numba/mistral_common pins)
  - full Linux locks `requirements/colab-py31{2,3}.lock`, generated and verified on Linux CI
  - in-kernel import of the editable install
  - the lock check no longer fails on upstream releases

  Mistake: PR #11 was merged with red CI because the merge was chained with `;`; it was fixed in #12.
- **2026-11-17** (Aniket, Colab Pro L4) Observed: 1.94 units/h (Colab UI), 887.57 units available,
  NVIDIA L4 23034 MiB, driver 580.82.07.

  **Week-1 probe round 1** (`probe_report.json`, 10 steps, PLACEHOLDER hyperparameters, probe-only
  prompts; Python 3.13.16, torch 2.14.0, CUDA 13.0):
  - L4, 1.7B gold, micro 16: **OOM** (21.96 GiB in use of 22.03 GiB)
  - L4, 1.7B gold, micro 8: **runs**. Peak 20.14 GiB allocated, 21.46 GiB reserved, 21.94 GiB per
    nvidia-smi (≈ 0.1 GiB headroom). Steady step 20.9 s (range 15.3–24.7 s); model save 5.3 s.
    Extrapolated 300 steps (training only, no eval, no Drive sync) ≈ 1.77 h ≈ 3.4 units.
  - gold drift, bf16 batch 16 vs fp32 batch 1 (256 canned texts): median 0.028, p99 0.108,
    max 0.178; 1.6 % within 1e-3. Check (2)'s target is 1e-3.
  - vLLM, same per-request seeds twice in one engine: **not identical**; within-group samples all
    distinct (1.0).

  Round 2 diagnostics are written (`MODE="probe_diag"`) but have not run yet.

## Next steps
1. Aniket: run probe round 2 (`MODE="probe_diag"`) and bring back `probe_diag_report.json`:
   worst-case memory, the gold drift split into batch vs precision, vLLM determinism diagnosis.
2. Humans: decide the three probe items under "Open decisions".
3. Splits → Drive `data/splits.json`; 3-step GPU smoke (`MODE="smoke"`).
4. Pilot (10k samples; needs Aniket's go-ahead) → marker and constants.
5. Siddharth's sign-off, dated predictions, then commit `docs/prereg.md`. Only then main runs.

## Open decisions (humans)
Accepted on 2026-11-16 (`docs/decisions.md`). Still open:
- marker, variants, t, a (pilot); hash-arm parameters (Siddharth); Siddharth's sign-off
- **from the probe (2026-11-17):**
  - **Fallback ladder:** micro 16 OOMs on L4. Prereg A8 orders the fallbacks A100 → 0.6B gold →
    smaller micro-batch. L4 at micro 8 keeps the 1.7B gold and the same 128 samples per optimizer
    step (gradient accumulation), but skips the A100 rung and has ≈ 0.1 GiB headroom.
  - **Gold tolerance:** check (2) is 1e-3; the bf16 batch-16 drift is about 100× larger. Options:
    fp32 or batch-1 gold, score the confirmatory eval U in fp32 offline, or a looser tolerance.
  - **vLLM determinism (T4):** repeated seeded generation is not identical, so GPU resume is not
    bitwise exact. Round 2 tells seeding failure apart from numerical nondeterminism.

## Blockers
- Main runs are blocked until the prereg is signed and committed.
- 27B judge endpoint and credentials have not been provided (needed only for the real gold check).
- Poster-session date is unknown (the schedule assumes week 10, ≈ Dec 1–4).
- Siddharth's Drive quota is unknown; ask before storing runs on his account (≈ 18 GB/run estimated).
- The three probe items above need human decisions before the prereg can fix the run setup.

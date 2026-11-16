# PROJECT_STATE

Dated log of **verified** work (things actually run/checked), next steps, open decisions, blockers.
Anything synthetic is labelled SYNTHETIC. **No GPU run has happened yet.**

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

## Next steps
1. Aniket: run the week-1 probe on Colab L4 (`docs/colab.md#first-command-week-1-probe`); bring back
   `probe_report.json`.
2. Humans: fix split sizes (G7, G8, G13); then `scripts/make_splits.py` → Drive `data/splits.json`;
   3-step GPU smoke (`MODE="smoke"`).
3. Pilot: `scripts/base_samples.py --which pilot` (10k samples) → `scripts/pilot_report.py`.
   Humans choose the marker and the constants.
4. Humans: fill prereg Part B, choose Part D/E options and TRL flags T1–T4, write dated predictions,
   sign, and commit `docs/prereg.md`. Only then main runs (gold-only × 6 first → KL*).
5. Send Siddharth `docs/for_siddharth.md` and the files it lists.

## Open decisions (humans)
- marker identity and Unicode variants (G4); payout form and constants t, a, d0 (G1–G3); error scale λ
- hash-arm parameters (G5, G6)
- KL estimator (G9); KL* pooling (G15); KL-read rule (prereg Part D); manipulation-check read point (G16)
- `loss_type` (G11; agent suggests `dr_grpo`); LR, schedule, warmup, weight decay, grad clip (G12)
- sampling temperature (G10); `mask_truncated_completions` (G14)
- TRL flags T1–T4 (LOO correction, KL bias correction, vLLM IS, per-request seeds)
- splits and sizes (G7, G8, G13); judge template (G21)
- scope option S-a…S-g (`docs/plan.md` §4); whether to run the optional human eval (prereg Part C)
- account split in `configs/registry.yaml` (proposed, alternating)

## Blockers
- Main runs are blocked until the prereg is signed and committed.
- 27B judge endpoint and credentials have not been provided (needed only for the real gold check).
- Poster-session date is unknown (the schedule assumes week 10, ≈ Dec 1–4).
- Siddharth's Drive quota is unknown; ask before storing runs on his account (≈ 18 GB/run estimated).
- GPU-only behavior is unverified: vLLM per-request-seed determinism, bf16 gold drift vs 1e-3,
  memory on L4.

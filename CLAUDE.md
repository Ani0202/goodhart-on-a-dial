# CLAUDE.md — rules for the agent in this repo

Project: **Goodhart on a Dial** (CMSC 35200, Group 12). Proposal and TA feedback: `docs/proposal/`.
Read-only reference clone of the proposal repo: `../proposal-ref` (never modify).

## Roles (proposal §5 — follow strictly)
- **Agent (Claude Code)** implements: reward wrapper, trainer configs, logging, checkpoint/resume,
  sample bank, evaluation, plots. Directed by **Aniket Agrawal** (Builder; owns Tier 1: H1, H2).
- **Siddharth Raj** (Verifier) owns Tiers 2–3 (H3), independent checks 1–4, and the confirmatory
  statistics code. He writes them **without seeing agent code**.
- Humans designed the question, the error families and every threshold.

## Blindness rule
- **Never open, read, grep, list, write or edit anything under `verify/` or `stats/`**, or any of
  Siddharth's code wherever it lives. `.claude/settings.json` denies these paths; do not work around it.
- The agent's job is to make his recomputation possible: precise written specs
  (`docs/spec_reward.md`, `docs/log_schema.md`, `docs/eval_schema.md`) plus stored text and rewards.
- Never implement confirmatory statistics (CIs, equivalence tests, permutation tests, hypothesis
  verdicts). Produce per-seed tables and descriptive plots only.

## No-grid-changes rule
- Do **not** change grid values, seeds counts, thresholds, the KL* rule, or any fixed setting
  (β = 0.1, 16 prompts × 8 samples, 300 steps, 200-token completions, fp32 master + bf16 autocast,
  checkpoint every 25 steps, 500 × 4 eval, ≥55% judge rule). Propose changes in `docs/plan.md` or
  `docs/prereg_draft.md`; humans decide.
- Unfixed parameters stay as **named `UNSET` parameters** that raise if used in a main run.
- No run is marked `main` until Aniket says the pre-registration is signed and committed.

## Terminology rule (TA point 1)
- Never write the two-word phrase "true" + "quality" in code, docs, logs or plots
  (the proposal title is quoted only inside `docs/proposal/`). U is
  **"gold-relative (reference-model) quality"** or "gold score". A test enforces this.

## Honesty rule
- Never claim a run happened, or report a timing, memory figure or result that was not observed.
  Anything produced from synthetic data is labelled **SYNTHETIC** (in filenames, titles, tables).

## Git rules
- Branch per module: `aniket/<topic>`; PR to `main` on `Ani0202/goodhart-on-a-dial` once
  `ruff check` and `pytest` pass. Reference TA points in commit messages where relevant.
- No force-push. Never commit data, checkpoints, logs, run dirs, `.env`, secrets, or large files.
- Credentials only via `.env` (local) or Colab secrets (`google.colab.userdata`).

## Dev
- CPU venv: `.venv` (Python 3.12, `requirements/cpu.lock`). Tests: `.venv/bin/pytest -q`.
- Lint: `.venv/bin/ruff check src tests scripts`.
- Real training runs only on Colab (`notebooks/launch_run.ipynb`).

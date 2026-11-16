# Goodhart on a Dial

CMSC 35200 (Deep Learning Systems) — Group 12 — Aniket Agrawal (coordinator, Builder),
Siddharth Raj (Verifier).

**Question.** When KL-regularized RLOO / GRPO optimizes a proxy reward R = U + E(y), does the
*shape* of the constructed error E (learnable marker error with Slow/Linear/Fast growth above the
base p90, vs. hash-based independent error with Gaussian/Pareto tails) decide how much
**gold-relative (reference-model) quality** U is lost at a matched KL budget KL*?

- Policy: `Qwen/Qwen2.5-0.5B-Instruct`; gold U: `Skywork/Skywork-Reward-V2-Qwen3-1.7B`
  (a learned reward model — U is a gold-relative score, not a measure of human benefit).
- Prompts: UltraFeedback. Trainer: TRL `GRPOTrainer` (pinned), varying only advantage scaling.
- Proposal, TA feedback: [`docs/proposal/`](docs/proposal/). Plan & schedule: [`docs/plan.md`](docs/plan.md).
- Pre-registration (**DRAFT**, not yet signed): [`docs/prereg_draft.md`](docs/prereg_draft.md).
- Reward spec for independent reimplementation: [`docs/spec_reward.md`](docs/spec_reward.md).
- Log / eval table schemas: [`docs/log_schema.md`](docs/log_schema.md), [`docs/eval_schema.md`](docs/eval_schema.md).
- TRL behavior notes: [`docs/trl_behavior.md`](docs/trl_behavior.md).
- Status log: [`PROJECT_STATE.md`](PROJECT_STATE.md). Agent rules: [`CLAUDE.md`](CLAUDE.md).
- Verifier handoff: [`docs/for_siddharth.md`](docs/for_siddharth.md). Colab operator guide: [`docs/colab.md`](docs/colab.md).

## Layout
```
configs/          base.yaml (fixed settings) + one YAML per arm; registry.yaml (arm,seed -> account)
src/goodhart/     rewards/ train/ runlog/ eval/ judge/ colab/ plots/
scripts/          pilot, sample bank, probe, eval, judge, export tools
notebooks/        Colab launcher
tests/            pytest (CPU, tiny models, synthetic data)
docs/             specs, plan, prereg draft, TA response
```
`verify/` and `stats/` (if present) belong to the Verifier; the agent never opens them.

## Local dev (CPU only)
```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements/cpu.lock && .venv/bin/pip install -e . --no-deps
.venv/bin/ruff check src tests scripts && .venv/bin/pytest -q
```

## Running on Colab
Open `notebooks/launch_run.ipynb` on an L4/A100 runtime, set `ARM`, `SEED`, `COMMIT`, and run all.
The HF token is read from Colab secrets (`HF_TOKEN`). Runs resume automatically from the latest
complete checkpoint on Drive. See `docs/colab.md`.

## Reproducing one arm from this README (milestone M5)
See `docs/colab.md#reproduce-one-arm`.

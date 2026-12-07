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
- Pre-registration (signed; `PREREG_SHA` 917cfec): [`docs/prereg.md`](docs/prereg.md); amendments and decisions:
  [`docs/decisions.md`](docs/decisions.md).
- **Final report:** [`docs/report/report.pdf`](docs/report/report.pdf) (source `docs/report/report.tex`).
- Reward spec for independent reimplementation: [`docs/spec_reward.md`](docs/spec_reward.md).
- Log / eval table schemas: [`docs/log_schema.md`](docs/log_schema.md), [`docs/eval_schema.md`](docs/eval_schema.md).
- TRL behavior notes: [`docs/trl_behavior.md`](docs/trl_behavior.md).
- Status log: [`PROJECT_STATE.md`](PROJECT_STATE.md). Agent rules: [`CLAUDE.md`](CLAUDE.md).
- Verifier handoff: [`docs/for_siddharth.md`](docs/for_siddharth.md). Colab operator guide: [`docs/colab.md`](docs/colab.md).

## Results in one paragraph
42 pre-registered runs (41 plus one cross-platform bridge rerun) finished; every reward and gold score was recomputed by the Verifier.
At the registered read point KL\* = 4.83 nats, the H1 gap Slow − Fast under RLOO is +0.151 σ_U
(Verifier: 95 % CI [0.124, 0.178]) → **neither supported nor refuted**. H2 and H3 primary reads were not made
(GRPO, batch-std and one Pareto run never reach KL\*); fallbacks are sensitivity analyses. Descriptively,
Fast/Linear marker errors later collapse RLOO to all-`(` output, while hash (independent) errors, Pareto included,
still gain gold-relative quality. See the report for the full results, caveats and disclosures.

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

Agent-driven launches use the Colab CLI (`scripts/colab_cli_launch.py`); it runs the notebook's own cells at
the pinned `COMMIT`, refuses (arm, seed) pairs that the registry assigns to the other account, and records status on the VM.

## Reproducing one arm from this README (milestone M5)
1. `git checkout 0edf1ef` (the main-run `COMMIT`; each run's `versions.json` records it).
2. In `notebooks/launch_run.ipynb` on an L4: `MODE="train"`, `STATUS="dev"` (writes to `runs/_dev/...`;
   `main` would resume the registered run's folder), `ARM`, `SEED`,
   `COMMIT="0edf1ef543ab38fe587adc07c837a8bfdc8eff2e"`, `PREREG_SHA="917cfec69b91e1ecc586608dc10b59c6809fbe91"`; run all.
   Then `MODE="eval"` for the same (ARM, SEED, STATUS). The eval needs a base point under `runs/_dev/base/eval`:
   run `MODE="base_eval"` with `STATUS="dev"`, or copy the canonical `runs/base/eval` there (same prompts and model).
3. Compare `eval/curve.csv` with the original run's. GPU runs are not bitwise reproducible; the bridge rerun
   (`marker_fast_rloo` seed 0 on the other platform) differs by 0.033 σ_U at KL\* and follows the same path.
   Done once for `gold_only_rloo` seed 0 (2026-12-04): ΔU at KL\* 0.461 vs 0.422, step 300 0.629 vs 0.640,
   every evaluated step within 0.045 σ_U (report, "Noise floor and reproducibility"). Dev-status run,
   not in any read and not covered by the Verifier's checks.
Known issue (observed 2026-12-04 on a fresh Colab L4): the first train launch failed with
`ImportError: cannot import name '_TrimmedRelease' from 'packaging.version'`. The image ships an older `packaging`,
pip upgrades it while the kernel keeps the old module loaded. Relaunching the same cell (or restarting the runtime
after the install) fixes it; the failed attempt wrote only `run_identity.json`, so nothing needs cleaning up.
More detail: `docs/colab.md#reproduce-one-arm`.

## Rebuilding the report (CPU)
With the per-run folders (`<account>/<tier>/<arm>/seed<k>/...`) under `SHARED_RESULTS`:
```bash
.venv/bin/python scripts/make_report.py --root SHARED_RESULTS --out reports/final          # figures + tables
.venv/bin/python scripts/training_diagnostics.py --root SHARED_RESULTS --out reports/final/tables \
    --base-samples DRIVE_ROOT/runs/base/eval/samples_step_00000.jsonl.gz   # prereg Part H (needs step/sample logs)
.venv/bin/python scripts/report_tex_tables.py --tables reports/final/tables --out docs/report/tables
cp reports/final/figures/*.pdf docs/report/figures/
cd docs/report && pdflatex report.tex && pdflatex report.tex
```
All of these are descriptive. Confirmatory statistics (CIs, tests, verdicts) are the Verifier's and are quoted
in the report from his signed-off output.

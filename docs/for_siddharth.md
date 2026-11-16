# Handoff to the Verifier (Siddharth)

Everything you need for checks 1–3 and the confirmatory statistics is a **document or a data file**.
You never need to read `src/`. Please keep your code outside this repo, or under `verify/` and `stats/`;
the agent is configured never to open those paths.

| Need | Read | Data |
|---|---|---|
| Check 1: recompute E and R from text to 1e-9 | `docs/spec_reward.md` (§2–§5, §7–§8) | sample logs `logs/samples/chunk_*.jsonl.gz` + `resolved_config.yaml → error.*` |
| Check 2: re-score U to 1e-3 | `docs/spec_reward.md` §6 | `prompt`, `completion`, `U` in the sample logs |
| Check 3: whitespace/Unicode variants hash identically | `docs/spec_reward.md` §2, §5 | `tests/fixtures/reward_vectors.jsonl` (groups `ws`, `fw`, `nl` must share `canon_hash`, `sha256_hex`, `u`; TEST constants) |
| Check 4: 50 calibration pairs for the 27B judge | `src/`-free interface: pair file JSONL `{pair_id, prompt, candidate, baseline, meta}` | run `scripts/judge_gold_check.py --pairs your_pairs.jsonl --out DIR` (Aniket runs it, or you run it with your own `.env`) |
| Statistics (CIs, equivalence, permutation, verdicts) | `docs/eval_schema.md` | `per_seed_reads.csv` (one row per run × read rule × value column), `eval/curve.csv`, `eval/samples_step_*.jsonl.gz` |
| H3 duplicate rate | `docs/log_schema.md` (`is_revisit`, `dup_prev`, `dup_in_group`, `canon_sha256`) | sample logs |
| What TRL actually computes | `docs/trl_behavior.md` | — |

Flags already raised for you:
- **Spec §8:** Pareto values with very small u can make two correct `pow` implementations differ by
  more than 1e-9 absolute. A relative tolerance is suggested; your call.
- **Spec §6:** bf16 batched gold scoring vs the 1e-3 target is measured by the GPU probe
  (`probe_report.json → gold_drift`).
- **Measured:** on Linux vs macOS, regenerating the conformance vectors differed by at most 1.1e-16.

The marker payout form and every error constant are still **UNSET**. They become fixed in the
pre-registration (`docs/prereg_draft.md` Part B). Until then the conformance vectors use TEST constants.

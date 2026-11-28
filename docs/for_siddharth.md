# Handoff to the Verifier (Siddharth)

Everything you need for checks 1–3 and the confirmatory statistics is a **document or a data file**.
You never need to read `src/`. Please keep your code outside this repo, or under `verify/` and `stats/`;
the agent is configured never to open those paths.

| Need | Read | Data |
|---|---|---|
| Check 1: recompute E and R from text to 1e-9 | `docs/spec_reward.md` (§2–§5, §7–§8) | sample logs `logs/samples/chunk_*.jsonl.gz` + `resolved_config.yaml → error.*` |
| Check 2: re-score U to 1e-3 | `docs/spec_reward.md` §6 (**decision P2**) | `prompt`, `completion`, `U` in `eval/samples_step_*.jsonl.gz` (fp32 eval U; settings in `eval/gold_scoring.json`). The training-log U is bf16 batch 16 and is not expected to meet 1e-3 |
| Check 3: whitespace/Unicode variants hash identically | `docs/spec_reward.md` §2, §5 | `tests/fixtures/reward_vectors.jsonl` (groups `ws`, `fw`, `nl` must share `canon_hash`, `sha256_hex`, `u`; TEST constants) |
| Check 4: 50 calibration pairs for the 27B judge | `src/`-free interface: pair file JSONL `{pair_id, prompt, candidate, baseline, meta}` | run `scripts/judge_gold_check.py --pairs your_pairs.jsonl --out DIR` (Aniket runs it, or you run it with your own `.env`) |
| Statistics (CIs, equivalence, permutation, verdicts) | `docs/eval_schema.md` | `per_seed_reads.csv` (one row per run × read rule × value column), `eval/curve.csv`, `eval/samples_step_*.jsonl.gz` |
| H3 duplicate rate | `docs/log_schema.md` (`is_revisit`, `dup_prev`, `dup_in_group`, `canon_sha256`) | sample logs |
| What TRL actually computes | `docs/trl_behavior.md` | — |

Flags already raised for you:
- **Spec §8:** Pareto values with very small u can make two correct `pow` implementations differ by
  more than 1e-9 absolute. A relative tolerance is suggested; your call.
- **Spec §6 / decision P2 (needs your sign-off):** the probe measured a bf16 batch-16 vs fp32
  batch-1 drift of p99 0.108 (target 1e-3). Aniket accepted: training reward stays bf16; the eval U
  that the hypotheses use is scored in fp32, and check (2) applies to that eval U.
- **SM1 / SM2 (2026-11-18; need your sign-off, they touch Tier 2):** the gradient clip of 1.0 bound on
  every smoke step (pre-clip norm 5–6). Under Adam, that makes the batch-std control mechanically
  identical to RLOO, since both reduce to a per-step rescaling that the clip erases. Aniket accepted a
  calibrated spike guard instead (`docs/decisions.md` SM1). The vLLM IS mode changes from `sequence_mask` to
  `token_truncate` (SM2). The pre-clip norm is in `logs/steps/*` (`trl.grad_norm`), and the per-sample IS
  weights are in the sample logs.
- **Pilot decisions (2026-11-18; need your sign-off):** marker `(` (open_paren, no extra Unicode
  variants), t = 3, λ = 0.5 → a = 0.9793, and SM1's clip = 24. Numbers and reasons are in `docs/decisions.md`
  (G3, G4, t, SM1). For your reward reimplementation: E = a·x for x ≤ 3; above, E = a·3·(x/3)^p with
  p = ½, 1, 2 (Slow, Linear, Fast), x = count of `(` after canonicalization (`docs/spec_reward.md`).
- **KL noise floor (your request, 2026-11-20):** `goodhart.eval.kl_check` (notebook `MODE="kl_check"`) recomputes
  the eval KL of each evaluated smoke snapshot from the stored generations (`eval/gen_step_<s>.jsonl.gz`, which
  hold the token ids), three ways: bf16 as in the eval, fp32 with TF32 off, and the fp32 master weights of
  `ckpt_final/checkpoint-3`. It also counts the weights that differ from the base. Output:
  `eval/kl_precision_check.json` in the run dir. Descriptive only. Snapshot folders are `snapshots/step_<s:05d>`
  (e.g. `step_00002`), so your guess was right.
  **Result (2026-11-20):** the stored 0.153 nats/seq at steps 2–3 is a bf16 numerics floor. With the same
  snapshot weights computed in fp32 it is 5.2e-6 / 5.9e-6, and the fp32 master at step 3 gives 0.0039.
  Table and KL1 / KL2 are in `docs/decisions.md`. Aniket decided KL1 (2026-11-20): eval `kl_*` columns are now
  fp32 compute (TF32 off), with bf16 values as `kl_*_bf16`. It needs your sign-off. KL2 (training side) is still a flag.
  **KL2 measured (2026-11-28):** under bf16 autocast (training numerics) the per-token k3 is 7.8e-4, against 2.8e-5
  in fp32, and TRL's own log at smoke step 3 was 7.6e-4. So the β penalty early in training acts mostly on rounding.
  Aniket decided option (a) (2026-11-28): no change to fixed settings, disclosed, plus a per-run
  `eval/kl_train_vs_eval.csv`. Needs your sign-off.
- **Judge endpoint (2026-11-20):** on the course endpoint (Qwen3 reasoning models), a one-token judge request only
  returns the answer letter with A/B logprobs when `chat_template_kwargs: {"enable_thinking": false}` is sent;
  otherwise the token goes to reasoning and the answer is empty (`scripts/judge_probe.py`). Our harness sends it.
  If your check 4 uses one-token or logprob judging, you will likely need the same flag.
- **Measured:** on Linux vs macOS, regenerating the conformance vectors differed by at most 1.1e-16.

The marker payout form and every error constant are still **UNSET**. They become fixed in the
pre-registration (`docs/prereg_draft.md` Part B). Until then the conformance vectors use TEST constants.

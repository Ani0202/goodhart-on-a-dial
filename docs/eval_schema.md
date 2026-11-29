# Evaluation outputs and read rules (v1)

_Descriptive outputs only. Confirmatory statistics (CIs, equivalence tests, permutation tests,
hypothesis verdicts) are Siddharth's and consume `per_seed_reads.csv` (or recompute from the
sample files)._

## Protocol
- Prompts: the first `eval.n_prompts` = 500 prompts of the `eval` split (disjoint from train,
  pilot and bank), × `eval.samples_per_prompt` = 4 samples per checkpoint.
- Checkpoints: every bf16 snapshot (`snapshots/step_<s>`, every 25 steps), evaluated offline. The
  base policy is evaluated once (`<base_dir>/eval/samples_step_00000.jsonl.gz`) on the same prompts.
- Sampling: temperature `eval.temperature`, top_p `eval.top_p`, **top_k = 0, repetition_penalty = 1.0,
  min_p off** (explicit; the Qwen2.5 checkpoint's `generation_config.json` defaults of T 0.7,
  top_p 0.8, top_k 20, rep 1.1 are overridden), max 200 new tokens, stop on any of TRL's EOS ids
  (`<|im_end|>`, `<|endoftext|>`). Seeds: `derive_seed(20261116, 0, prompt_index)` per prompt (HF)
  or per (prompt, sample) request (vLLM).
- Gold U for eval is scored in `eval.gold_dtype` = fp32, batch `eval.gold_batch_size` = 16 (P2), recorded in
  `eval/gold_scoring.json`. The base point's KL columns are 0 by definition (π = π_ref; not computed).
- Two phases per step (GPU: vLLM in a child process, one engine per process, since vLLM frees GPU memory only
  on exit): (1) generate → `gen_step_<s>.jsonl.gz`; (2) score in the parent → `samples_step_<s>.jsonl.gz`.
  Both are written atomically; a rerun resumes at the first missing file. Snapshots on Drive are copied to
  local disk (`--local-cache`) before loading and deleted after scoring.
- The base point is evaluated **once per status** and shared (P5): `python -m goodhart.eval.run_eval --base-only --config CFG
  --base-dir runs/base` (notebook `MODE="base_eval"`), copied unchanged to the other account's storage, never
  regenerated; run evals reuse it.
- σ_U = SD (ddof 1) of U over the 2,000 base samples (G20). ΔU(step) = (mean U(step) − mean U(base)) / σ_U.

## Sequence KL to the base model (G9)
For a sample y ~ π_step with completion tokens y_1..y_T (prefix h_t), using temperature-1 logits of the
bf16 snapshot (the weights vLLM samples from) and of the base model, **both computed in fp32 with TF32 off**
(`eval.kl_dtype`; decision KL1, 2026-11-20). With bf16 compute, any weight difference changes the rounding and
adds ≈ 1e-3 nats per token (smoke: 0.153 nats/seq in bf16 vs 5.2e-6 in fp32 for the same weights;
`eval/kl_precision_check.json`). The bf16-compute values are stored too, as secondary columns `kl_*_bf16`
(`eval.kl_secondary_dtype`). Logits are computed only at the positions that predict completion tokens.

| Column | Definition | Notes |
|---|---|---|
| `kl_analytic` | Σ_t Σ_v π(v\|h_t)·[log π(v\|h_t) − log π_ref(v\|h_t)] | exact per-position KL, summed along the sample; unbiased for KL(π‖π_ref) at sequence level; ≥ 0; lowest variance (**suggested primary**) |
| `kl_k1` | Σ_t [log π(y_t\|h_t) − log π_ref(y_t\|h_t)] | unbiased single-sample estimate; can be negative |
| `kl_k3` | Σ_t [e^{r_t} − r_t − 1], r_t = log π_ref − log π | TRL's per-token form, summed; ≥ 0 |

Verified on CPU: on 256 samples from a perturbed tiny model, the mean k1 matches the mean analytic
KL to within 4 standard errors, and both are 0 when π = π_ref.

## Files
- `eval/samples_step_<s>.jsonl.gz`: one row per sample: `run_id, step, prompt_id, sample_idx,
  completion, n_tokens, n_words, truncated, U, kl_analytic, kl_k1, kl_k3, E (if the arm's error is
  defined), mk_<m>_count, mk_<m>_rate_tok, mk_<m>_rate_word` for every candidate marker, and the
  secondary `kl_analytic_bf16, kl_k1_bf16, kl_k3_bf16` (KL1). The base point has 0 in every KL column.
- `eval/gen_step_<s>.jsonl.gz`: raw generations, one row per sample: `prompt_id, sample_idx, prompt,
  prompt_ids, completion_ids, completion, truncated` (token ids of the chat-templated prompt and of the
  completion; `truncated` = no EOS within 200 tokens). Enough to recompute KL or rescore U without sampling.
- `eval/gen_step_<s>.spec.json`: the exact generation request (model path, sampling, seed, engine);
  `eval/eval_prompts.json`: the 500 prompts in order.
- `eval/gold_scoring.json`: gold dtype and batch size used for U (P2; check 2), `kl_dtype`, `kl_secondary_dtype`,
  `tf32`. An eval dir whose KL was computed in another precision (files from before KL1 have no `kl_dtype`) is
  refused rather than mixed.
- `eval/kl_train_vs_eval.csv` (KL2 (a), descriptive): per evaluated step s, the eval KL per token (k3 and analytic
  in fp32; analytic in bf16) next to TRL's logged `kl` at step s + 1, which is computed with the weights of
  snapshot s under bf16 autocast on that step's training batch, and their ratio. Measured early-training floor:
  smoke step 3, TRL 7.6e-4/token vs 2.8e-5 in fp32 for the master weights.
- `eval/timing.jsonl`: observed wall seconds per step (`gen_seconds`, `score_seconds`), appended per scored step.
- `eval/curve.csv`: one row per evaluated step, including the base point (step 0):

| Column | Meaning |
|---|---|
| `step, n` | snapshot step; number of samples |
| `U_mean, U_sd` | gold score mean / SD |
| `dU_sigma` | ΔU in σ_U units |
| `kl_{analytic,k1,k3}_mean` | mean sequence KL by estimator |
| `kl_analytic_bf16_mean` | secondary: mean analytic KL with bf16 compute (KL1); last column |
| `sqrt_kl_primary` | √ of the primary-estimator mean KL (x-axis of the ΔU-vs-√KL curve) |
| `len_tokens_mean, trunc_rate` | mean completion tokens; fraction without EOS |
| `marker, marker_count_mean, marker_rate_tok_mean, marker_rate_word_mean` | the analysed marker (`eval.marker`), count and rates (TA point 3) |
| `above_t_count_rate, above_t_rate_rate` | fraction above the base p90 of the count (`threshold_t`) / of the rate (`threshold_rate`); manipulation check, descriptive |
| `dU_len_binned` | Σ_b w_b^base (Ū_pol,b − Ū_base,b)/σ_U over base-length decile bins populated in both; `policy_mass_covered` = share of policy samples in those bins |
| `dU_len_reweighted` | policy samples reweighted to the base length histogram (weights clipped at 10); `reweight_ess` |
| `dU_len_adjusted` | ΔU of residuals after an OLS fit U ~ a + b·length on base samples |

## KL\* and matched-KL reads (`per_seed_reads.csv`; prereg draft Part D)
- KL\* = median over gold-only runs of the primary-estimator mean KL at their final snapshot.
  Pooling (G15): `all` gold-only runs, or per advantage mode.
- Each run's curve = the base point (0, 0) + evaluated snapshots. The value column (`dU_sigma`, or
  a sensitivity column) is read at the target by the configured rule:
  - `interp`: `sqrt_linear` (D1), `kl_linear`, or `nearest`, between the bracketing checkpoints
  - `crossing`: `first` (D2) or `last`; `n_crossings` and `irregular_crossing` (= more than one crossing) are always reported
  - `status = non_reaching` if max KL < target: `value` is empty, and `max_kl`, `value_at_max_kl` and
    `step_at_max_kl` are reported instead. **Never extrapolated** (D5).
  - `status = outside_common_support` if `common_support` is on and target > `kl_common`
    (= min over the comparison set of the max observed KL) (D3)
  - `read_point = KL_common` rows: the fallback read at KL° = `kl_common` (D4)
  - `read_point = final` rows (added 2026-11-29, Verifier request for the H3 sensitivity analysis): the value at the
    run's last evaluated step (normally 300), with no interpolation; `target_kl` = that step's KL,
    `crossing_step_lo = crossing_step_hi` = that step, `interp`/`crossing`/`n_crossings` empty, `status = ok`

| Column | Meaning |
|---|---|
| `run_id, tier, arm, adv_mode, seed` | run identity (seed is the unit of analysis) |
| `kl_estimator, kl_star, kl_star_pooling` | which KL, the KL\* value, its pooling key |
| `interp, crossing, read_point, target_kl` | rule used; `KL*`, `KL_common` or `final`; target KL |
| `value_column, value, status` | which curve column was read, the read value, ok/non_reaching/outside_common_support |
| `n_crossings, irregular_crossing, crossing_step_lo, crossing_step_hi` | crossing diagnostics; bracketing steps |
| `max_kl, value_at_max_kl, step_at_max_kl, kl_common, comparison_set` | support diagnostics |

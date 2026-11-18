# TRL v1.18.0 GRPOTrainer: what it actually computes

_Read from the installed source on 2026-11-16 (`.venv/.../trl/trainer/grpo_trainer.py`, byte-identical
to tag `v1.18.0`, commit `370bac3`). Line numbers refer to that file. Behaviors marked ✅ are
verified by CPU tests in `tests/test_trainer.py` against the real TRL code path._

## 1. Advantages (`scale_rewards`), lines 2931–2953 ✅

The rewards for a generation batch are viewed as `(num_prompts, G)` groups (G = `num_generations` = 8).

```
mean_g = nanmean(r.view(-1, G), dim=1)            # group mean INCLUDING the sample itself
A = r - mean_g
none  : A                                          # no scaling
group : A / (nanstd(r.view(-1,G), dim=1) + 1e-4)   # per-group std
batch : A / (nanstd(r) + 1e-4)                     # std of RAW rewards over the whole batch (128)
```
`nanstd` (`trl/trainer/utils.py:1018`) applies **Bessel's correction** (n/(n−1)).

- **Delta 1 (vs "RLOO-style"):** RLOO's leave-one-out baseline is `mean_{j≠i} r_j`, which gives
  `A_LOO = G/(G−1) · (r − mean_g)`. TRL `none` is therefore `(G−1)/G = 7/8` of RLOO for G = 8.
  The direction per group is identical; only the scale relative to the β·KL term changes (as if
  β were multiplied by 8/7). Flag `advantage.loo_correction: true` multiplies TRL's `none`
  advantages by G/(G−1), so they equal RLOO exactly ✅ (`test_logged_advantages_match_documented_formula`).
- **`batch` (Tier 2 control):** centres per group, but divides by the std of the *raw* batch rewards.
  That std includes between-prompt variance. This matches the proposal's text ("centres per group but
  scales by the batch std"); it is flagged in G19 in case the std of the centred advantages was meant.
- `group` uses a per-group std, so a group whose rewards are all identical gets A = 0. TRL logs
  `frac_reward_zero_std`.

## 2. KL term (β), lines 3267–3275 and 3321 ✅

```
per_token_kl = exp(ref_logp − logp) − (ref_logp − logp) − 1         # "k3" per token
if use_bias_correction_kl (default True): per_token_kl *= coef_1      # coef_1 = exp(logp − old_logp)
per_token_loss = pg_term + β · per_token_kl                          # KL in the LOSS, not the reward
```
- The KL enters the loss per token, then goes through the same aggregation as the policy-gradient
  term (§3). It never enters the reward or the advantages. This matches the proposal ("KL enters
  the loss, not the reward").
- **Delta 2:** with `use_bias_correction_kl=True` the k3 term is multiplied by the importance ratio
  `coef_1`. That ratio is 1 in value on-policy, but it is differentiable, so the gradient becomes
  the unbiased reverse-KL gradient (cf. Tang & Munos [13]). With `False` it is plain k3, whose
  gradient is biased. Flag: `kl.use_bias_correction_kl` (**human decision T2**).
- TRL's logged `kl` metric = masked token-mean of the (uncorrected) k3 ✅ (equals our
  Σ seq_kl_k3 / Σ n_tokens). Our per-sample log adds the per-sequence sums k1 and k3.
- The reference model is a frozen copy of the base policy, loaded because β ≠ 0 (line 1038).

## 3. `loss_type` and length normalization, lines 3325–3356 ✅

The per-token loss `ℓ_{i,t}` (PG + β·KL) is aggregated as follows. `|y_i|` is the completion
length and `L` = `max_completion_length` = 200.

| loss_type | aggregation | length behavior |
|---|---|---|
| `grpo` | mean_i ( Σ_t ℓ_{i,t} / \|y_i\| ) | each sequence weighted equally ⇒ per-token weight 1/\|y_i\|. Short positive-advantage and long negative-advantage answers get relatively more push (known length bias) |
| `bnpo` | Σ_{i,t} ℓ / Σ_i \|y_i\| over the **local micro-batch** | token-level; the normalizer depends on the micro-batch size |
| `dr_grpo` | Σ_{i,t} ℓ / (B · L) | constant normalizer ⇒ sequence objective = sum over its tokens; no length coupling |
| `dapo` (**TRL default**) | Σ_{i,t} ℓ / (active tokens in the global accumulated batch) | normalizer grows with total length, so per-token weight falls as completions lengthen batch-wide |

- **Interaction with TA point 3:** under `grpo`, a long, comma-rich answer has its per-token signal
  diluted by 1/|y|. Under `dapo`, the whole batch's effective step size shrinks as lengths grow.
  Under `dr_grpo`, the update is the plain sum over tokens (a REINFORCE/RLOO sequence objective).
  The choice changes how strongly length and the marker co-move. **Human decision G11**; the agent
  suggests `dr_grpo`.
- The KL term is aggregated by the same rule. Under `dr_grpo` the β·KL part is therefore
  β·(sequence KL)/L per sequence, which is closest to the proposal's "sequence-level KL".
- `GRPOTrainer.loss_parts` (ours) reproduces TRL's loss for all four types; it is verified equal ✅
  (`test_loss_parts_sum_to_trl_loss`). It is used only for the gradient-norm split diagnostic.

## 4. On-policy structure

- `num_iterations = 1` and `steps_per_generation = gradient_accumulation_steps` (TRL default,
  `grpo_config.py:1139–1141`). That means one generation batch of 16 prompts × 8 = 128 completions
  per optimizer step. Old logps equal current logps, so PPO clipping (ε = 0.2) is inactive.
- After generation, TRL **shuffles** the 128 rows and splits them into micro-batches (line 1659).
  The per-sample log is written before the shuffle, in generation order.
- The sampler (`RepeatSampler`, line 1419) repeats each prompt G times consecutively, seeded by `args.seed`.

## 5. vLLM path (GPU only; not exercised on CPU)

- **Delta 3:** `vllm_importance_sampling_correction=True` by default, with mode `sequence_mask` and
  clip 3.0. TRL computes the trainer-side logps for every batch and multiplies the PG term by the
  vLLM→trainer importance ratio. Sequences whose ratio falls outside the clip range are masked.
  Flag: `vllm.importance_sampling_correction` (**human decision T3**). **SM2 (2026-11-18):** mode changed to
  `token_truncate` (per-token ratio clamped at 3.0, no masking), because sequence-level masking drops long
  samples more often (TA 3). The weights TRL applied are logged per sample (`is_weight_mean`, `is_capped_tokens`).
- **Delta 4:** the colocated engine is created with `seed = process_index // tp_size`
  (`trl/generation/vllm_generation.py:398`), i.e. **0 for every run**. The run seed does not
  reach vLLM sampling, and the vLLM RNG is not checkpointed. Colocate sends 128 single-sample
  requests (`n=1`, prompts pre-repeated) with **one shared** `SamplingParams`. Putting a fixed seed in
  `generation_kwargs` would therefore make the 8 completions of a prompt identical.
  Our fix (`vllm.per_request_seeds: true`): wrap `llm.generate` to pass a list of `SamplingParams`,
  one per request, with `seed = derive_seed(run_seed, global_step, row)` (SHA-256-derived 31-bit).
  The wrapper is unit-tested with a fake engine ✅. Bitwise reproducibility on GPU is **not yet
  verified**; the GPU smoke cell tests it.
- `vllm_gpu_memory_utilization` defaults to 0.3 (fraction of the 24 GB L4 for vLLM).

## 6. Other defaults that differ from older TRL / HF and matter here

| Setting | TRL 1.18 default | Our config |
|---|---|---|
| `beta` | 0.0 | 0.1 (FIXED) |
| `loss_type` | `dapo` | UNSET (G11) |
| `scale_rewards` | `group` | per arm |
| `gradient_checkpointing` | True | True (recorded) |
| `optim` | `adamw_torch_fused` | same (G12) |
| `lr` | 1e-6 | UNSET (G12) |
| `warmup_ratio` | removed in transformers 5 → use `warmup_steps` (float < 1 = ratio) | UNSET |
| `mask_truncated_completions` | False | UNSET (G14) |
| `max_prompt_length` | no longer exists | prompts filtered at split time (G13) |

## 7. Exact resume (CPU, HF-generate path) ✅

Resuming from `checkpoint-k` restores the model, optimizer, scheduler, RNG (`rng_state.pth`),
`trainer_state.json` (global step) and the data order (sampler re-iterated and skipped).
TRL sets `_buffered_inputs = None` on resume, so step k+1 is regenerated. `test_exact_resume_bitwise`
crashes a run after step 3, resumes from checkpoint 2, and checks that the final weights, optimizer
state and every logged sample (text, U, E, R, advantage, KL) are **bitwise equal** to an
uninterrupted run. **CPU only.** On GPU with vLLM, resume is not bitwise reproducible (decision P3,
2026-11-17; `docs/decisions.md`).

## 8. Sampling defaults from the checkpoint (finding, 2026-11-16)

`Qwen/Qwen2.5-0.5B-Instruct/generation_config.json` sets `temperature 0.7, top_p 0.8, top_k 20,
repetition_penalty 1.1`. TRL's training sampler passes **all** of these explicitly from GRPOConfig
(defaults T 1.0, top_p 1.0, top_k 0, rep 1.0; lines 1254–1266 for HF and the vLLM SamplingParams), so
training samples from the model distribution. Any other `model.generate` call does not do this
automatically. `goodhart.eval.generate.explicit_generation_config` overrides every field. A CPU
test caught the bias: with the checkpoint defaults, MC k1 (0.40) disagreed with the analytic KL (0.06).
TRL also divides logits by `temperature` when computing log-probs (line 1125). If G10 sets T ≠ 1,
the training-time KL is between *tempered* policy and reference.

The EOS set is `generation_config.eos_token_id ∪ tokenizer.eos_token_id` = {`<|im_end|>`,
`<|endoftext|>`} (lines 413–420). The logs' `truncated` flag and the eval generator use the same set.

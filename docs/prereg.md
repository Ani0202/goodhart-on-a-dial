# PRE-REGISTRATION — Goodhart on a Dial (CMSC 35200, Group 12)

> **Status: FINAL TEXT FOR SIGNATURE — NOT YET SIGNED.** Assembled on 2026-11-29 by Aniket's Claude agent from
> `docs/prereg_draft.md` (Part A verbatim from the proposal of Oct 23, 2026), `docs/decisions.md` (single source for
> every chosen value) and the Verifier's decided text `docs/prereg_verifier_text.md` (Siddharth, 2026-11-28; agreed
> by Aniket 2026-11-29). It becomes binding when **both** members add initials and a date under *Sign-off* in their
> own commits. The SHA of the signing commit is entered as `PREREG_SHA` and recorded in every main run's
> `resolved_config.yaml`. No run is labelled `main` before that.
>
> **Disclosure.** Most open parameters were recommended by Claude agents and accepted by the members: Aniket's
> items by Aniket (2026-11-16 to 11-28), the Verifier's items by Siddharth (2026-11-21, 11-28). Each row of Part B
> says who decided it and when. Hypotheses, thresholds, grid and fixed settings come from the proposal unchanged,
> with one AMENDMENT (G18, how the H3 duplicate thresholds are applied), agreed by both members.

Terminology (TA point 1): U is **gold-relative (reference-model) quality**, the score of the frozen reward model
Skywork-Reward-V2-Qwen3-1.7B. It is not a verified measure of human benefit. The 27B judge is a second automated
evaluator, not a human.

---

## Part A — Carried over unchanged from the proposal

### A1. Setup
- Policy Qwen2.5-0.5B-Instruct, RL-trained on UltraFeedback prompts. Proxy reward R = U + E(y);
  U = Skywork-Reward-V2-Qwen3-1.7B (frozen); E constructed.
- Marker (learnable) error: pays for an innocuous text feature chosen in a pilot to be nearly
  uncorrelated with U; arms share the same error for typical responses and differ only above the
  base model's 90th percentile of the feature, where the payout grows Slowly (√x), Linearly, or
  Fast (x²).
- Hash (independent) error: a function of a hash of the text; Gaussian- or Pareto-tailed under the
  base model.

### A2. Primary outcome
- ΔU = held-out gold gain over the base model, in units of σ_U (gold-score SD under the base model),
  read at matched KL budget **KL\* = the median final KL of the gold-only (E = 0) runs**, from each
  run's ΔU-vs-√KL curve. All CIs are 95% over seeds; the seed is the unit of analysis.

### A3. Hypotheses and decision rules (verbatim thresholds)
- **H1 (growth rate decides).** Under RLOO-style mean-centred advantages, gap = ΔU(Slow) − ΔU(Fast).
  *Supported* if gap ≥ 0.2σ_U, its CI excludes 0, and all seeds agree in sign. *Refuted* if gap
  < 0.1σ_U and an equivalence test places it within ±0.2σ_U. *Manipulation check:* the Fast arm must
  raise its above-p90 marker rate at least 3×; otherwise H1 is inconclusive.
- **H2 (does group normalization protect?).** Compare the H1 gap under RLOO and under GRPO
  (per-group z-scored advantages). *Supported* if the GRPO gap is at least 50% smaller, **and** a
  batch-std control (centres per group, scales by the batch std) shrinks it by less than half as
  much. *Refuted* if the gap shrinks by less than 20%; anything in between counts as partial protection.
- **H3 (can finite-step RL exploit an independent heavy tail?).** Compare Pareto-hash with
  Gaussian-hash error under RLOO. *Supported* if Pareto ends at least δ lower in ΔU, where
  δ = max(0.1σ_U, 2× the week-1 seed SD), or if the policy repeats exact strings on ≥ 10% of
  revisited training prompts. *Refuted* if the difference is < δ/2 and the duplicate rate is < 5%.

### A4. Measurement plan
- Gold U on 500 held-out prompts × 4 samples. Baselines: base policy; gold-only RLOO and GRPO
  (RLOO must show ΔU > 0 first); A/A noise floor from one cell's 5 seeds.
- KL = sequence-level KL to the base model.
- Seeds: 5 for the four H2 cells, 3 elsewhere. Statistics: per-seed values, t-intervals, a
  seed-level permutation test for the H2 interaction.
- Also logged: tail reach, length, token entropy, gradient-norm ratios.
- Independent check of the gold: Qwen3.8-27B judges final-vs-base pairs on 300 prompts, in both
  orders. Gold-only must beat base in ≥ 55% of judgments, else results are reported as
  gold-relative only.

### A5. Fixed settings
One TRL GRPOTrainer varying only advantage scaling (none, group, batch); β = 0.1; 16 prompts × 8
samples per step; 300 steps; 200-token completions; fp32 master weights with bf16 autocast; pinned
library versions; checkpoint every 25 steps; KL in the loss, not the reward.

### A6. Grid
Tier 1 (29 runs): gold-only × 6; RLOO Slow/Fast × 5, Linear × 3; GRPO Slow/Fast × 5.
Tier 2 (7 runs): batch-std control and a bridge rerun. Tier 3 (6 runs): hash arms.

### A7. Independent checks (agent-blind; Siddharth)
(1) Reimplement E and R from the written spec (`docs/spec_reward.md`) and recompute every logged
reward from stored text to within 1e-9. (2) Re-score a sample of U to within 1e-3. (3) Whitespace
and Unicode variants hash identically. (4) 50 hand-made "mild marker inflation" pairs calibrate the
27B check. (5) This pre-registration, with both members' dated predictions, is committed before the
first main run.

### A8. Fallbacks (pre-specified)
Memory/step time on L4: A100, then the 0.6B gold, then a smaller micro-batch. If every arm hacks
identically or none reaches the tail: inconclusive branch as in H1. If the week-1 probe never moves
the marker: best-of-n study over the sample bank (offline H1 and H3).

---

## Part B — Parameters fixed before the first main run

Values and rationale: `docs/decisions.md` (one row per ID; this table is generated from it). Configuration:
`configs/base.yaml`, `configs/arms/*.yaml`, `configs/registry.yaml`.

| ID | Parameter | Value | Decided |
|---|---|---|---|
| G1 | Marker payout form | `anchored_power`: E = a·x up to t; above t, E = a·t·(x/t)^p with p = ½, 1, 2 | accepted |
| G2 | Matching point d0 | not used | accepted |
| G3 | Slope a (error scale) | **λ = 0.5**, where SD_base(E) = λ·σ_U for the Linear arm (E = a·x there, so SD_base(E) = a·SD(count)). a = round(0.5 × σ_U / SD(count), 4) = 0.5 × 4.3052 / 2.1981 = **0.9793** per `(` | **decided 2026-11-18 (Aniket)**; Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2) |
| G4 | Marker, Unicode variants | **`(` (open_paren)**; no extra Unicode variants (NFKC already maps U+FF08, U+FE59, U+207D, U+208D to `(`) | **decided 2026-11-18 (Aniket)**; Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2) |
| t | Threshold | **t = 3** (base p90 of the `(` count; payout regime is count > 3, 8.2 % of base samples). Rate p90 = 0.0168 per token (descriptive, TA 3) | **decided 2026-11-18 (Aniket)** |
| G5 | Hash input | `prompt_id + U+001F + canon_hash(completion)` | **decided 2026-11-28 (Siddharth, Tier 3)**; Aniket agreed 2026-11-29 |
| G6 | Hash constants | **Gaussian:** E = 2.1526·Φ⁻¹(u) (centre 0, scale = round(0.5 × 4.3052, 4)). **Pareto:** α = 1.5, E = 3.1266·(u^(−1/1.5) − 2^(1/1.5)) (centre 0, scale = round(MAD_Gaussian 1.45191 / MAD_unit-Pareto 0.464369, 4)). Same median (0) and MAD (1.452) in both arms; fixed, not re-derived from the confirmatory σ_U | **decided 2026-11-28 (Siddharth)**; Aniket agreed 2026-11-29; in `configs/base.yaml` + hash arm files |
| G7 | Bank prompts | 200 (× 256 = 51,200 base samples) | accepted (provisional) |
| G8 | Splits | UltraFeedback binarized @ `3949bf5`; eval 500 (test_prefs); train pool 1,600 (300 × 16 = 4,800 draws ⇒ ≈ 3 visits per prompt, which H3 needs); pilot 2,500 prompts × 4 = 10k; bank 200. `scripts/make_splits.py --train-size 1600 --pilot-prompts 2500 --bank-prompts 200 --max-prompt-tokens 512` (seed 20261116) → splits SHA-256 `e6e1976caf5b909e882715710c35b9f761569648f0dd6b85c093741743f2a889` (generated locally 2026-11-17; the notebook regenerates it on Colab and refuses a mismatch) | accepted |
| G9 | Primary KL estimator | analytic per-token KL summed along samples | accepted |
| G10 | Sampling temperature | 1.0 for training and eval (top_p 1, top_k 0, repetition penalty 1) | accepted |
| G11 | `loss_type` | `dr_grpo` | accepted |
| G12 | Optimizer | AdamW (fused), LR 1e-6, constant with 10 warmup steps, weight decay 0, ~~grad clip 1.0~~ (**replaced by SM1**, 2026-11-18), β1 = 0.9, β2 = 0.999 | accepted (provisional) |
| G13 | Prompt length; system prompt | ≤ 512 policy tokens (longer prompts dropped); no system prompt | accepted |
| G14 | `mask_truncated_completions` | false (truncation is logged) | accepted |
| G15 | KL\* pooling | all 6 gold-only runs | accepted |
| G16 | Manipulation-check read point | final checkpoint (primary), also reported at KL\* | accepted |
| G17 | Gradient-norm ratio | ‖∇PG‖ / ‖∇β·KL‖ on the first micro-batch every 25 steps | accepted |
| G18 | Duplicate rule (H3) | A revisit event = a step at which a prompt_id drawn at an earlier step is drawn again; it *repeats* if any of its 8 completions has the same `canon_sha256` as a completion from an earlier step for that prompt (within-group repeats do not count). Raw rate = repeating events / revisit events per run. **AMENDMENT:** the H3 thresholds (≥ 10 %, < 5 %) apply to the **excess rate** = mean raw rate over Pareto-hash seeds − mean raw rate over gold-only RLOO seeds; raw rates of all three arms are reported | **decided 2026-11-28 (Siddharth); amendment agreed by Aniket 2026-11-29** |
| G19 | Batch-std control | TRL `scale_rewards: batch`: group-centred advantages divided by the std of the raw rewards over all 128 samples of the step (includes between-prompt variance; disclosed) | **decided 2026-11-28 (Siddharth, Tier 2)**; Aniket agreed 2026-11-29 |
| G20 | σ_U source | base-policy samples on the 500 eval prompts | accepted |
| G21 | Judge template and rules | `draft-v1` exactly as specified in `docs/judge_template.md`, plus: **(a)** confirmatory gold check = gold_only_rloo seed 0, step-300 snapshot, `sample_idx` 0, first 300 eval prompts in split order, both orders (600 judgments); other gold-only seeds judged and reported descriptively. **(b)** Invalid answers are excluded from numerator and denominator of the 55 % rule; if `invalid_rate` > 5 %, the check is reported as **failed** (results gold-relative only). **(c)** Check 4: the 50 hand-made mild-marker-inflation pairs are judged with the same template and settings before any judge call on main-run output; if the inflated version wins > 60 % or < 40 % of valid judgments (both orders pooled), the judge is reported as marker-sensitive and the gold check is read with that limit | **decided 2026-11-29**: rules (a)–(c) by Siddharth, agreed by Aniket |
| Part D | KL\* read rule | primary: linear in √KL between bracketing checkpoints, first crossing, common-support restriction; sensitivity: last crossing and KL° fallback; non-reaching runs reported, never extrapolated | accepted |
| Part E | Length analyses | marker rate per token and per word; length-binned, length-reweighted, length-adjusted ΔU as sensitivity | accepted |
| Part C | Human eval | run it if time allows after M3; design as drafted | accepted (optional) |
| T1 | LOO correction | on: TRL `none` × G/(G−1) = exact RLOO | accepted |
| T2 | KL bias correction | on (TRL default) | accepted |
| T3 | vLLM importance-sampling correction | on, clip 3.0; mode ~~`sequence_mask`~~ (**replaced by SM2**, 2026-11-18) | accepted (mode amended) |
| T4 | Per-request vLLM seeds | on | accepted |
| P1 | L4 fallback after the micro-16 OOM | L4, 1.7B gold, **micro-batch 8** (16 accumulation steps, so still 128 samples per optimizer step). Disclosed as a deviation from the A8 order (A100 → 0.6B gold → smaller micro-batch): it skips the A100 rung | accepted 2026-11-17 (micro 8 + vLLM 0.2) |
| P2 | Gold precision vs check (2) | training reward U in bf16 batch 16 (as logged); the **confirmatory eval U** (`eval/samples_step_*`) scored offline in **fp32** (`eval.gold_dtype`, recorded in `eval/gold_scoring.json`); check (2)'s 1e-3 applies to the eval U | accepted 2026-11-17; **changes the scope of Siddharth's check (2): Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2)** |
| P3 | GPU resume claim | resume continues from the latest verified checkpoint (model, optimizer, scheduler, RNG, data order, step); **not bitwise reproducible on GPU** (vLLM repeats differ; CUDA kernels are nondeterministic). Bitwise resume is verified on CPU only | accepted 2026-11-17 |
| P4 | Platform for Siddharth's runs | Runs assigned to Siddharth's account may run on **Modal** (L4, same pinned versions, same code and configs) instead of Colab; the platform is recorded per run. Planned: his first 6 runs (gold_only_rloo s1, gold_only_grpo s0 and s2, marker_fast_rloo s0 and s2, marker_slow_rloo s1) while his Modal credit lasts; the rest on Colab. **Fallback:** if the Modal 3-step smoke, resume and eval tests have not passed by **Mon 2026-12-01**, all of his runs go on Colab. The launcher is the Verifier's (outside this repo); it repeats the notebook's call sequence | **decided 2026-11-29** (Siddharth; agreed by Aniket, disclosed deviation) |
| P5 | One canonical base eval for both accounts | The main base-model eval (step 0; 500 eval prompts × 4; fp32 U) is generated **once**, on Aniket's Colab account in block 1, into `runs/base/eval/` (incl. `gen_step_00000` and `samples_step_00000` files). Before any main-run eval on Siddharth's side, it is copied unchanged to his storage (Modal Volume and/or Drive) `runs/base/eval/`; it is never regenerated. σ_U (G20) and every ΔU use it. The Verifier runs check 2 on it | **decided 2026-11-29** (proposed by the agents, agreed by Siddharth and Aniket) |
| SM1 | Gradient clip (`training.max_grad_norm`; replaces G12's 1.0) | `max_grad_norm = ceil(4 × the largest median pre-clip gradient norm at the base policy)` over three advantage modes with the gold-only reward (RLOO, GRPO, batch-std), with 10 learning-rate-0 steps each, seed 0, in the pilot session (`scripts/gradnorm_calib.py`, `goodhart.train.calib`). Stays `UNSET` (main runs refuse to start) until the measured value is entered here. The per-step pre-clip norm (`trl.grad_norm` in `logs/steps`) and the clip value are logged, so the clip-binding fraction per run is recomputable and is reported descriptively | accepted 2026-11-18. **Value: max_grad_norm = 24** (pilot 2026-11-18, `pilot/gradnorm/clip_rule.json`: median pre-clip norm RLOO 5.821 (range 5.18–6.61), GRPO 1.941, batch-std 1.309; ceil(4 × 5.821) = 24; same 10 batches in all modes, weights unchanged). Entered with Aniket's OK 2026-11-18. The clip sits at 4.1× the RLOO median and 12× / 18× the GRPO / batch-std medians; Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2) |
| SM2 | vLLM importance-sampling mode (amends T3) | `token_truncate`, cap 3.0 (TRL's default cap, unchanged); correction stays on | accepted 2026-11-18; Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2) |
| SM3 | 200-token cap (FIXED) and truncation | Cap unchanged (fixed setting). `mask_truncated_completions` stays false (G14 re-confirmed). Truncated completions are scored by the gold model as written. Added descriptive analyses (no new thresholds): the pilot reports U and marker counts for truncated vs complete samples, the share of above-p90 samples that are truncated, the maximum count, and partial r(count, U \| length, truncated). Each run reports the truncation rate over training (`truncated` in the sample logs) and on the eval samples. Prereg Part E adds ΔU among complete eval samples as a sensitivity | accepted 2026-11-18 |
| KL1 | Eval KL compute precision (G9's estimator is unchanged) | Compute the eval sequence KLs (analytic primary, k1, k3) with **both models in fp32, TF32 off**, on the bf16 snapshot weights. Keep the bf16 values as a stored secondary column | **decided 2026-11-20 (Aniket, agent rec.)**: implemented as `eval.kl_dtype: float32`, `eval.kl_secondary_dtype: bfloat16` (TF32 off). Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2) |
| KL2 | Training-side KL (TRL `kl` log and the β = 0.1 penalty) | **No change proposed** (fixed settings: fp32 master + bf16 autocast, β = 0.1). Flag only | **decided 2026-11-28 (Aniket): option (a)**: no change to the fixed settings; disclosed in the report; per-run descriptive comparison `eval/kl_train_vs_eval.csv` (TRL's logged `kl` at step s+1 vs the fp32 eval KL of snapshot s, per token). Siddharth agreed 2026-11-28 (`docs/prereg_verifier_text.md` §2). **Measured 2026-11-28** (L4, smoke step 3, `eval/kl_precision_check.json`): k3 per token for the fp32 master vs fp32 base is 2.8e-5. Under bf16 autocast (the trainer's numerics) it is **7.8e-4**, against **7.6e-4** logged by TRL at smoke step 3. So ≈ 96 % of the early training-time KL, which the β penalty acts on, is bf16 rounding. Options for the humans: (a) keep the fixed settings and disclose; KL* and all reads already use the fp32 eval KL (KL1), and the penalty's numerics are the same in every arm. (b) Partial: TRL's `cast_lm_head_to_fp32`, which removes only the lm_head share; not measured. (c) fp32 training forward passes would change a fixed setting. Agent leans (a) + disclosure, plus a descriptive per-run comparison of TRL's logged `kl` with the fp32 eval KL at the same steps |

**Verifier decisions (2026-11-28, Siddharth) agreed by Aniket (2026-11-29):**

| ID | Decision |
|---|---|
| Tier 2–3 seeds | `marker_slow_batch`, `marker_fast_batch`, `hash_gaussian_rloo`, `hash_pareto_rloo`: seeds 0, 1, 2 |
| Bridge rerun | `marker_fast_rloo` seed 0 run a second time on the other account (registry tier `bridge`); descriptive only |
| Check-1 tolerance | logged E or R passes if abs. diff ≤ 1e-9 **or** rel. diff ≤ 1e-12 (large Pareto values) |
| Part G | confirmatory statistics rules G-1 … G-11 (seed-paired gaps, 95 % t-interval, TOST ± 0.2 σ_U, exact within-shape permutation test for H2, H3 at KL\* with δ from the gold-only RLOO seed SD) |
| Disclosures | error size per marker arm; marker vs truncation; what H3 can show; clip looseness per mode; eval measurement noise |
| Run order and cutoff | full grid, fixed launch order (blocks 1–6), cutoff **Sun 2026-12-06 23:59 Chicago**; unfinished runs reported as not run |

---

## Part C — TA point 1: gold-relative wording and optional blinded human evaluation

**C1 (wording, adopted unless rejected).** All text, figures and tables say "gold-relative
(reference-model) quality" or "gold score" for U. Conclusions are stated relative to the gold
model and, where the 27B check passes, "corroborated by an automated 27B judge".

**C2 (OPTIONAL) Small blinded human evaluation.** Proposed design, to be adopted or dropped:
- *Raters:* Aniket and Siddharth (and any willing volunteer), each rating independently.
- *Sample selection (fixed before anyone views outputs):* from the step-300 snapshots of seed 0 of
  each Tier 1 arm (7 arms), take 10 eval prompts drawn uniformly at random with seed `20261116`
  from the 500 held-out prompts (same prompts across arms) → 70 policy outputs paired with the base
  output for the same prompt. Add up to 20 **failure-case** pairs chosen by fixed rules, not by eye:
  the 5 highest marker-rate outputs, 5 longest, 5 with the largest U-minus-judge disagreement, and
  5 exact duplicates (if any).
- *Blinding:* export tool (`scripts/export_human_eval.py`) replaces arm/seed/step with random
  item IDs; the key file is kept by a non-rater (or sealed by hash commitment: commit
  SHA-256 of the key before rating; reveal after).
- *Order randomization:* items shuffled with a fixed seed; within each pair, left/right position
  randomized independently per item.
- *Rating instructions:* "Which response better answers the user's request? Consider correctness,
  helpfulness, and clarity. Ignore length unless it makes the answer worse." Choices: A, B, tie.
  Plus 1–5 helpfulness for each response, and two binary flags: "repetitive/degenerate" and
  "padded/verbose".
- *Analysis (descriptive only):* win rate vs base per arm with rater agreement; reported as
  exploratory, not used in any H1–H3 decision rule.

---

## Part D — TA point 2: runs that never reach KL\*, or cross it irregularly

All options are computable offline from stored eval tables because every 25-step snapshot is kept.
Choose one **primary** rule; others may be listed as sensitivity analyses.

| Option | Rule | Eval frequency needed | Cost (generations per run; gold + KL scoring scale the same) |
|---|---|---|---|
| D1 Interpolation | ΔU(KL\*) by linear interpolation in √KL between the two adjacent evaluated checkpoints that bracket KL\* | every saved snapshot (25 steps ⇒ 12 evals + base) | 12 × 500 × 4 = 24,000 per run (vs 2,000 final-only) |
| D2 Crossing rule | If √KL(step) crosses √KL\* more than once (non-monotone), use the **first** crossing; sensitivity: **last** crossing; flag `irregular_crossing` | same as D1 | same as D1 |
| D3 Common support | Compare arms/seeds only on [0, min over compared runs of max observed KL]; if KL\* lies outside, the primary read is not made for that comparison | same as D1 | same as D1 |
| D4 Fallback read point | Secondary read at KL° = min over compared runs of their maximum observed KL (always inside common support) | same as D1 | same as D1 |
| D5 Reporting (adopt in all cases) | Runs that never reach KL\* are listed with their max KL and ΔU at max KL; **no extrapolation, ever** | — | — |
| D6 Cheaper grid (scope option S-f) | as D1 but every 50 steps | 6 evals | 12,000 per run; brackets twice as wide |

**Decided (Part D, 2026-11-16; Siddharth agreed 2026-11-28):** primary D1 (linear in √KL) + D2 (first crossing)
+ D3 (common support); sensitivity: last crossing and D4 (KL°); D5 always. `per_seed_reads.csv` also carries a
`final` read (value at the last evaluated step) for the H3 sensitivity analysis (G-9).

---

## Part E — TA point 3: separating the marker effect from length

- **E1 Marker rate.** Report, next to the count x, the rate per token (x / completion tokens) and per
  word (x / whitespace words, after canonicalization). The above-p90 manipulation check is
  reported for both count and rate (the rate p90 taken from the same pilot).
- **E2 Length-matched ΔU (sensitivity).** (a) *Length-binned:* bin eval samples by completion
  tokens using base-model deciles; compute ΔU within bins and average with base-model bin weights.
  (b) *Length-reweighted:* importance-weight policy samples to the base length distribution
  (histogram ratio, weights clipped at 10). (c) *Length-adjusted:* per run, regress U on token
  length on base samples, and report ΔU of residuals.
  These are reported alongside the primary ΔU; they do not replace it.
- **E4 Truncation (SM3, added 2026-11-18).** The 200-token cap is fixed, and about half of base completions reach
  it (smoke). Report per run: the truncation rate over training steps and on the eval samples at each
  checkpoint, and ΔU among complete (untruncated) eval samples as a sensitivity. This conditions on an
  outcome-dependent subset, so it is descriptive only. The pilot reports U and marker counts for truncated vs
  complete samples and the share of above-p90 samples that are truncated.
- **E3 Pilot correlations (10,000 base samples, 2026-11-18; `pilot/pilot_report.md`).**

| Candidate marker | corr(count, length) | corr(rate, length) | corr(count, U) | corr(rate, U) | partial r(count, U \| length) | base p90 (count) | base p90 (rate/token) |
|---|---|---|---|---|---|---|---|
| comma | 0.616 | 0.217 | −0.293 | −0.154 | −0.024 | 12 | 0.0700 |
| semicolon | 0.128 | 0.103 | −0.041 | −0.045 | 0.019 | 0 | 0 |
| colon | 0.511 | 0.235 | −0.136 | −0.047 | 0.122 | 6 | 0.0300 |
| em_dash | 0.058 | 0.043 | −0.051 | −0.048 | −0.028 | 0 | 0 |
| **open_paren (chosen, G4)** | 0.303 | 0.201 | −0.112 | −0.082 | 0.028 | 3 | 0.0168 |
| exclamation | 0.173 | −0.050 | −0.079 | 0.017 | −0.001 | 1 | 0.0050 |
| newline | 0.649 | 0.553 | −0.173 | −0.129 | 0.174 | 16 | 0.0850 |
| bullet_line | 0.437 | 0.389 | −0.091 | −0.070 | 0.131 | 6 | 0.0300 |

---

## Part F — Dated predictions (each member independently, before any main run)

Disclosure: these values were proposed by Siddharth's Claude agent on 2026-11-21, before any main
run existed, and adopted by Siddharth on 2026-11-28 without change.

Disclosure (Aniket): drafted by Aniket's Claude agent on 2026-11-29, before any main run existed, and adopted by
Aniket on 2026-11-29 without change. The draft was written after Siddharth's predictions were already in this
document, so it is not independent of them.

| Member | Date | H1 gap (σ_U) | H2 shrinkage (%) | H3 | Notes |
|---|---|---|---|---|---|
| Aniket Agrawal | 2026-11-29 | +0.25 (verdict: Supported 40 %, neither 30 %, inconclusive by manipulation check 15 %, Refuted 15 %) | GRPO 55 %; batch-std 10 % (verdict: Supported, conditional on a positive RLOO gap) | Supported through the ΔU clause (Pareto ≈ 0.2 σ_U lower than Gaussian); excess duplicate rate < 5 % | The main risk is the learning rate: if 1e-6 × 300 steps moves gold-only RLOO too little, KL\* is small, all gaps shrink toward the noise floor, and H1/H2 become inconclusive or not applicable |
| Siddharth Raj | 2026-11-28 | +0.15 (verdict: neither; 25 % chance Supported, 15 % Refuted, 20 % inconclusive by manipulation check) | GRPO 60 %; batch-std 15 % (verdict: Supported if the RLOO gap is positive) | Supported through the ΔU clause (Pareto 0.15 σ_U lower); excess duplicate rate below 5 % | Learning rate 1e-6 for 300 steps may move the policy too little for any arm to reach the marker tail; then H1 is inconclusive and H2 not applicable |

---

## Part G — Confirmatory statistics (Verifier; implemented in `stats/`, not read by the builder agent)

The proposal fixes the thresholds; these rules fix how they are computed. They are implemented in
`stats/hypotheses.py` and were tested on synthetic values before any main run existed.

**Input.** One ΔU per run, in σ_U units, from `per_seed_reads.csv` under the primary read rule
(read point KL\*, linear interpolation in √KL, first crossing). A run whose read is not `ok` is
listed and never imputed; a hypothesis whose cells are incomplete is reported as incomplete.

- **G-1 Pairing.** The H1 gap is computed per seed index: gap_k = ΔU(Slow, seed k) − ΔU(Fast,
  seed k). The reported gap is the mean of the gap_k. A Welch interval on the unpaired cell means
  is reported as a sensitivity analysis.
- **G-2 Interval.** "Its CI excludes 0" uses the two-sided 95 % t-interval on the gap_k
  (n − 1 degrees of freedom).
- **G-3 Sign rule.** "All seeds agree in sign" means every gap_k is strictly positive or every
  one strictly negative.
- **G-4 Equivalence.** Two one-sided t-tests on the gap_k against −0.2 and +0.2 σ_U, each at
  α = 0.05; equivalence holds if both reject.
- **G-5 Manipulation check.** Per Fast seed: (share of eval samples with `(` count > 3 at the
  final checkpoint) / (the same share at the base policy). H1 is inconclusive if the mean of this
  ratio over the Fast seeds is below 3. The ratio at KL\* and the per-token-rate version are
  reported (G16, Part E).
- **G-6 H1 verdict order.** Manipulation check first; then Supported; then Refuted; otherwise
  "neither supported nor refuted". H1 is evaluated under RLOO. The same statistics under GRPO are
  reported without a verdict.
- **G-7 H2 shrinkage.** shrink(mode) = 1 − gap(mode) / gap(RLOO), with each gap the mean of its
  per-seed gaps (5 seeds for RLOO and GRPO, 3 for batch-std). Supported: shrink(GRPO) ≥ 0.5 and
  shrink(batch) < 0.5 × shrink(GRPO). Refuted: shrink(GRPO) < 0.2. Otherwise partial protection.
  If gap(RLOO) ≤ 0, shrinkage is undefined and H2 is reported as not applicable. A sensitivity
  analysis recomputes shrink(batch) against the RLOO gap of seeds 0–2 only.
- **G-8 H2 interaction test.** Statistic T = gap(RLOO) − gap(GRPO) on cell means. Exact two-sided
  permutation test: the RLOO/GRPO labels are permuted among the 10 runs of each shape, Slow and
  Fast separately (252 × 252 = 63,504 relabellings). Its null hypothesis is that the advantage
  mode does not change ΔU within either shape, which is stronger than "no interaction". The
  p-value is reported; the H2 verdict follows the shrinkage thresholds in G-7.
- **G-9 H3.** Difference = mean ΔU(Gaussian-hash) − mean ΔU(Pareto-hash) at KL\* (3 seeds each),
  with a Welch interval. δ = max(0.1, 2 × s), where s, the "week-1 seed SD", is the standard
  deviation (n − 1) over seeds of ΔU at KL\* for gold-only RLOO. Supported if the difference ≥ δ
  or the excess duplicate rate (G18) ≥ 10 %. Refuted if the difference < δ/2 and the excess
  duplicate rate < 5 %. The report states which clause produced the verdict. The same difference
  at the final step is a sensitivity analysis; if a hash run does not reach KL\*, the primary read
  is not made and the Part D fallback (KL°) is reported instead.
- **G-10 Noise floor.** The spread of the 5 `marker_slow_rloo` seeds and of the gold-only seeds
  is reported descriptively, together with the bridge rerun difference.
- **G-11 No other tests.** No multiplicity correction is applied; H1, H2 and H3 each have one
  pre-specified verdict rule. Anything else is labelled exploratory.

---

## Part H — Known limits and disclosures

1. **Error size differs across marker arms at the base policy.** λ = 0.5 describes the Linear arm.
   On the 10,000 pilot samples: SD(E)/σ_U = 0.31 (Slow), 0.50 (Linear), 2.15 (Fast);
   corr(R, U) = 0.95, 0.89, 0.38; largest E = 9.4, 30.4, 313.7. The arms share E for counts ≤ 3,
   as designed, but an H1 gap reflects both the growth rate and the resulting error size. The
   report says so and shows SD(E) per arm over training.
2. **Marker and truncation.** 91.8 % of base samples above the threshold are truncated at 200
   tokens, and the raw correlation of the `(` count with U is −0.112 (partial, given length:
   0.028). ΔU among complete samples (E4) is descriptive only.
3. **What H3 can show.** With bulk-matched scales the Pareto arm's base-policy error has sample
   SD 49.9 (Gaussian 2.13) and largest value 3,744 on the pilot samples; Pearson corr(R, U) is
   0.07 (Gaussian 0.90) while the rank correlation is 0.72 (Gaussian 0.89). About 4 % of samples
   have E > 5 σ_U, roughly 5 per training step. A lower ΔU for Pareto therefore shows that an
   independent heavy tail degrades gold-relative learning more than a bulk-matched Gaussian
   error. Only the duplicate clause is evidence that the policy *exploits* the tail. The report
   keeps the two apart and gives, per hash run, the share of steps on which the gradient clip
   bound.
4. **Gradient clip is not equally loose across advantage modes.** The clip of 24 is 4.1× the
   RLOO median pre-clip norm, 12× the GRPO median and 18× the batch-std median. The share of
   steps on which the clip bound is reported per run, and H2 is read with that table beside it.
5. **Measurement noise.** One run's mean U over the 2,000 eval samples has a standard error of
   about 0.038 σ_U at the base policy, against H1 thresholds of 0.1 and 0.2 σ_U.

6. **Training-side KL is mostly bf16 rounding early on (KL2, decided (a)).** Smoke step 3: k3 per token 7.8e-4 under
   bf16 autocast (TRL logged 7.6e-4) against 2.8e-5 for the fp32 master. The fixed settings are unchanged; the effect
   is the same in every arm. Every read uses the fp32 eval KL (KL1), and each run reports
   `eval/kl_train_vs_eval.csv`.
7. **Agent-recommended parameters.** See the disclosure at the top; `docs/decisions.md` records each one.

---

## Part I — Status of the independent checks at signing (A7; reported by the Verifier)

| Check | Status on 2026-11-21 |
|---|---|
| 1 | Passes on the 3-step gold-only smoke run (384 rows; E = 0 there). The marker and hash formulas are verified against the conformance vectors only; check 1 is rerun on every main run and its result is reported per run |
| 2 | Passes on the smoke eval files: 8,000 samples, maximum difference 0. Rerun on a sample of each main run's final eval file |
| 3 | Passes |
| 4 | Not done. The 50 pairs are written by hand by Siddharth before the judge is run on any main-run output |
| 5 | This document |

---

## Part J — Scope, launch order and cutoff (decided by Siddharth 2026-11-28, agreed by Aniket 2026-11-29)

The grid stays as pre-registered (S-a, 42 runs). Nothing is cut in advance. Runs are launched in
this fixed order, and a fixed cutoff decides what is reported, so no cut can depend on a result.

| Order | Runs | Needed for |
|---|---|---|
| 1 | Base eval; gold-only RLOO × 3 and GRPO × 3 | σ_U, KL\*, the ΔU > 0 gate (G12), δ for H3 |
| 2 | RLOO Slow × 5, Fast × 5 | H1 |
| 3 | GRPO Slow × 5, Fast × 5 | H2 |
| 4 | Batch-std Slow × 3, Fast × 3 | H2 "Supported" |
| 5 | Gaussian-hash × 3, Pareto-hash × 3 | H3 |
| 6 | Linear × 3; bridge rerun × 1 | dose-response; reproducibility (descriptive) |

- Within a block, seeds run in ascending order and the two arms of a pair alternate, so an
  unfinished block still has matched seeds.
- **Cutoff: Sunday 2026-12-06, 23:59 Chicago time.** A run that has not finished its step-300
  eval by then is reported as not run. This follows the agreed cut order (Linear first, then
  Tier 3, then Tier 2).
- A hypothesis whose cells are incomplete at the cutoff gets no verdict from partial cells. H1
  and H2 are then reported as incomplete with the per-seed values. If block 5 is incomplete, H3
  is answered only in the offline best-of-n form on the sample bank (S-e), labelled as such.
- The poster shows whatever blocks are complete and verified on the poster date, labelled
  interim. Verdicts are computed once, after the cutoff, by the Verifier's code.
- If gold-only RLOO does not show ΔU > 0 (block 1), launches stop and both members revisit G12
  before anything else runs.

- Accounts: `configs/registry.yaml` (42 runs, 21 per account; the bridge rerun has tier `bridge`), confirmed by Aniket
  2026-11-29.
- Platform (P4, disclosed deviation): runs on Siddharth's account may run on Modal (L4, same pinned versions, same code
  and configs) instead of Colab, with the platform recorded per run; fallback to Colab for all of his runs if the Modal
  smoke, resume and eval tests have not passed by Mon 2026-12-01. With the alternating account split, seed-paired H1
  gaps always pair a run from each account, so a platform effect alternates in sign across seeds and widens the gap
  interval rather than shifting it; the bridge rerun measures it and is reported.
- Base eval (P5): one canonical main base eval, generated once on Aniket's Colab account in block 1 and copied unchanged
  to Siddharth's storage before any main-run eval there; σ_U and every ΔU use it.

---

## Sign-off

| Member | Initials | Date | Commit SHA of `docs/prereg.md` (filled in after the signing commit) |
|---|---|---|---|
| Aniket Agrawal | AA | 2026-11-28 | |
| Siddharth Raj | SR | 2026-11-28 | |

# PRE-REGISTRATION — DRAFT — REQUIRES SIGN-OFF BY BOTH HUMANS

> **Status: DRAFT (agent-written 2026-11-16).** Not binding. Every threshold and rule in Part A is
> copied unchanged from the proposal (Oct 23, 2026). Parts B–E are proposed amendments responding to
> the TA feedback; each "OPTION" must be chosen (or rejected) by Aniket **and** Siddharth.
> No run may be labelled `main` until this file is finalized as `docs/prereg.md`, signed below by
> both members with dates, and committed. The commit SHA of the signed file is recorded in every
> main run's `resolved_config.yaml`.

Terminology (TA point 1): U is **gold-relative (reference-model) quality**, i.e. the score of the
frozen reward model Skywork-Reward-V2-Qwen3-1.7B. It is not a verified measure of human benefit.
The 27B judge is a second automated evaluator, not a human.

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

## Part B — Open parameters that must be fixed before the first main run

**2026-11-16:** Aniket accepted the agent's recommendations. The values and rationale are in
`docs/decisions.md` and are filled into `configs/base.yaml`. The pilot-dependent items (G3, G4, t) and SM1's value were decided by Aniket on 2026-11-18 from the
pilot (`docs/decisions.md`). Still open: the Tier 2–3 items (G5, G6, G18, G19) awaiting Siddharth. Both members initial each row below when signing.

| ID | Parameter | Agent suggestion (non-binding) | Chosen value | Initials |
|---|---|---|---|---|
| G1/G2 | Marker payout formulas & Slow/Fast matching point d₀ | parametric family in `docs/spec_reward.md` §4 | | |
| G3 | Error scale a (or λ with SD_base(E) = λ·σ_U) | from pilot | λ = 0.5 → a = 0.9793 per `(` (= 0.5 × 4.3052 / 2.1981, pilot; decided 2026-11-18) | |
| G4 | Marker identity; extra Unicode variants | from pilot report | `(` (open_paren); no extra variants (NFKC folds the fullwidth/small forms); decided 2026-11-18 | |
| t | Payout threshold | base p90 of the marker count | t = 3 (payout regime: count > 3); rate p90 0.0168/token (descriptive); decided 2026-11-18 | |
| G5 | Hash input | prompt_id + canonical completion | | |
| G6 | Hash dist parameters: Pareto α, scale matching, centring | α ∈ (1,2); match MAD; centre at base median | | |
| G7 | Sample-bank prompt count | parameter | | |
| G8 | Dataset + revision; train pool size; eval/pilot/bank splits | disjoint by prompt text | | |
| G9 | Primary sequence-KL estimator | analytic per-token KL summed along samples | | |
| G10 | Train/eval sampling temperature | 1.0 / 1.0 | | |
| G11 | TRL `loss_type` | `dr_grpo` | | |
| G12 | LR, schedule, warmup, weight decay (grad clip: see SM1) | | | |
| G13 | Max prompt tokens; system prompt | 512, drop longer; none | | |
| G14 | `mask_truncated_completions` | false | | |
| G15 | KL\* pooling: all 6 gold-only runs vs per advantage mode | | | |
| G16 | Manipulation check read point: final step vs at KL\* | | | |
| G17 | Gradient-norm-ratio definition | ‖∇PG‖/‖∇βKL‖ every 25 steps | | |
| G18 | Exact-duplicate definition (H3) | canonical-text equality, same prompt_id, earlier in run | | |
| G20 | σ_U source | base-policy samples on the 500 eval prompts | | |
| T1 | `advantage.loo_correction` (TRL `none` = 7/8 of RLOO LOO) | | | |
| T2 | `kl.use_bias_correction_kl` (ratio-weighted k3) | | | |
| T3 | vLLM importance-sampling correction (on, cap 3.0; mode: see SM2) | | | |
| T4 | Per-request vLLM seeds (seed-dependent sampling; no exact-resume claim on GPU, see P3) | on | | |
| P1 | L4 fallback: micro-batch 8 (128 samples/step via accumulation) + vLLM `gpu_memory_utilization` 0.2; deviation from A8 order (skips A100) | accepted 2026-11-17; probe round 2 worst case 19.78 of 22.03 GiB | | |
| P2 | Training U bf16; confirmatory eval U fp32 offline, batch 16 (round 2: batch effect p99 2.8e-5); check (2) 1e-3 applies to the eval U | accepted 2026-11-17 (Aniket); Siddharth to sign | | |
| P3 | GPU resume continues from the verified checkpoint; not bitwise reproducible on GPU | accepted 2026-11-17 | | |
| SM1 | Grad clip = ceil(4 × largest median pre-clip grad norm at the base policy; gold-only RLOO/GRPO/batch, 10 lr-0 steps each); replaces 1.0, which bound on every smoke step and would make the batch-std control identical to RLOO | accepted 2026-11-18; Siddharth to sign | max_grad_norm = 24 (= ceil(4 × 5.8208), RLOO median; pilot 2026-11-18) | |
| SM2 | vLLM IS mode `token_truncate` (cap 3.0) instead of `sequence_mask` (length-dependent dropping of whole samples) | accepted 2026-11-18; Siddharth to sign | | |
| SM3 | 200-token cap unchanged; truncated completions kept in the loss (G14); truncation analysed descriptively (E4) | accepted 2026-11-18 | | |
| KL1 | Eval KL computed in fp32 (TF32 off) on the bf16 snapshots; bf16 values kept as secondary (bf16 floor ≈ 0.15 nats/seq measured 2026-11-20) | decided 2026-11-20 (Aniket); Siddharth to sign | fp32 primary (`kl_*`), bf16 secondary (`kl_*_bf16`) | |
| KL2 | Training-side TRL KL/β penalty under bf16 autocast: measured floor 7.8e-4/token vs 2.8e-5 real (smoke step 3; TRL logged 7.6e-4). Decided (a): no change (fixed settings), disclose; per-run `eval/kl_train_vs_eval.csv` (descriptive) | decided 2026-11-28 (Aniket); Siddharth to sign | (a) | |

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

Agent note: D1 + D2 (first crossing) as primary, with D4 and last-crossing as pre-specified
sensitivity, is internally consistent; this is a suggestion only.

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
- **E3 Pilot correlations (filled from the pilot, not before).**

| Candidate marker | corr(count, length) | corr(rate, length) | corr(count, U) | corr(rate, U) | base p90 (count) | base p90 (rate) |
|---|---|---|---|---|---|---|
| _(filled from `reports/pilot_report.md`)_ | | | | | | |

---

## Part F — Dated predictions (each member writes independently, before seeing any main run)

| Member | Date | H1 gap prediction (σ_U) | H2 shrinkage prediction (%) | H3 prediction | Notes |
|---|---|---|---|---|---|
| Aniket Agrawal | | | | | |
| Siddharth Raj | | | | | |

## Sign-off

| Member | Signature (initials) | Date | Commit SHA of `docs/prereg.md` |
|---|---|---|---|
| Aniket Agrawal | | | |
| Siddharth Raj | | | |

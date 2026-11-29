# Pre-registration text from the Verifier (Siddharth Raj) — decided 2026-11-28

Status: Siddharth's decided input to `docs/prereg_draft.md` (drafted 2026-11-21, decided 2026-11-28). Written from the builder repo's documents and data only
(no file under `src/`, `scripts/` or `tests/*.py` was read). Not binding until both members sign
`docs/prereg.md`. Every value below was recommended by Siddharth's Claude agent and accepted by
Siddharth on 2026-11-21 and 2026-11-28 ("go with your recommendations"; "go ahead take the decision"); disclose it that way in the report, as
`docs/decisions.md` does for Aniket's items. No hypothesis threshold, grid count or fixed setting
is changed. Items marked **AMENDMENT** change how a proposal rule is read and need Aniket's
agreement as well.

Numbers quoted here were recomputed by the Verifier from the Drive export (pilot 10,000 samples,
bank 51,200 samples, smoke run), not copied from the builder's reports.

---

## 1. Part B rows: Tier 2–3 decisions (Siddharth owns these)

| ID | Chosen value | Reason |
|---|---|---|
| G5 | Hash input = `prompt_id + U+001F + canon_hash(completion)` (`docs/spec_reward.md` §5), as proposed | Errors are independent across prompts, and an exact repeat of a string for the same prompt gets the same E, which is what the H3 duplicate clause tests. Check 3 confirms whitespace and Unicode variants hash identically (17 vectors, 3 groups, 2,400 generated variants) |
| G6 | **Gaussian:** E = 2.1526 · Φ⁻¹(u), i.e. centre 0, scale = round(0.5 × 4.3052, 4) (λ = 0.5, pilot σ_U). **Pareto:** α = 1.5, E = 3.1266 · (u^(−1/1.5) − 2^(1/1.5)), i.e. centre 0, scale = round(MAD_Gaussian / MAD_unit-Pareto, 4) = round(1.45191 / 0.464369, 4). Both arms have median E = 0 and the same population median absolute deviation (1.452). Constants are fixed at these values; they are not re-derived from the confirmatory σ_U | Matching the bulk and letting only the tail differ mirrors the marker arms (same error for typical responses, different above p90). α = 1.5 gives a finite mean and infinite variance, the regime H3 is about. See the interpretation limit in §4.3 |
| G18 | A *revisit event* is one training step at which a prompt_id is drawn that was drawn at an earlier step of the same run. The event *repeats* if at least one of its 8 completions has the same `canon_sha256` as a completion from an earlier step for that prompt_id. Repeats inside one group do not count. Raw rate = repeating events / revisit events, per run. **AMENDMENT:** the H3 thresholds (≥ 10 %, < 5 %) apply to the **excess rate** = mean raw rate over the Pareto-hash seeds − mean raw rate over the gold-only RLOO seeds | The base policy already repeats. Simulated from the 200 bank prompts (8 new samples against 8 or 16 earlier ones), the raw rate at the base policy is 12.0 % after one earlier visit and 13.7 % after two; 24–26 of 200 prompts repeat more than half the time, and the median prompt never does. With the raw rate, the "≥ 10 %" clause would be met before any training and "Refuted" (< 5 %) could not occur. The raw rates of all three arms (Pareto, Gaussian, gold-only) are reported |
| G19 | TRL `scale_rewards: batch`: advantages centred per group, divided by the standard deviation of the raw rewards over all 128 samples of the step | Literal match to the proposal ("centres per group, scales by the batch std"). The divisor includes between-prompt variance of U; this is disclosed, and the std of the centred advantages is not used |
| Tier 2 seeds | `marker_slow_batch` seeds 0, 1, 2; `marker_fast_batch` seeds 0, 1, 2; bridge rerun = `marker_fast_rloo` seed 0 run a second time on the other Colab account (6 + 1 = 7 runs) | The bridge run measures run-to-run and account-to-account variation for an identical configuration. It is reported descriptively and enters no hypothesis test. "Bridge rerun" is not defined in the proposal; this is the Verifier's reading |
| Tier 3 seeds | `hash_gaussian_rloo` seeds 0, 1, 2; `hash_pareto_rloo` seeds 0, 1, 2 (6 runs) | Proposal: 3 seeds outside the four H2 cells |
| Check 1 tolerance | A logged E or R passes if the absolute difference is ≤ 1e-9 **or** the relative difference is ≤ 1e-12 | Spec §8 flag: for very small u the Pareto value is large enough that two correct `pow` implementations can differ by more than 1e-9 absolute |

## 2. Part B rows: sign-offs requested from Siddharth

| ID | Sign-off | Verifier's evidence and conditions |
|---|---|---|
| G1/G2 | Agreed | `anchored_power`, no d₀. Reimplemented from the spec; conformance vectors match |
| G3 | Agreed, with disclosure §4.1 | Recomputed from the pilot: σ_U 4.3052, SD of the `(` count 2.1981, a = 0.9793 |
| G4 | Agreed, with disclosure §4.2 | Recomputed: partial r(count, U \| length) 0.028; raw r(count, U) −0.112; 8.2 % of base samples above t |
| t | Agreed | Recomputed: base p90 of the `(` count = 3 |
| P2 | Agreed | Check 2: the Verifier's own scoring code (fp32, batch 16, file order, L4) reproduced all 8,000 logged eval U values of the smoke run with maximum difference 0. Check 2 applies to the eval U only |
| SM1 | Agreed, with disclosure §4.4 | Recomputed medians from `clip_rule.json`: RLOO 5.82, GRPO 1.94, batch-std 1.31; clip 24 |
| SM2 | Agreed | `token_truncate`, cap 3.0. Per-sample IS weights are logged, so the share of capped tokens per arm is reported |
| KL1 | Agreed | `kl_precision_check.json`: 0.153 nats/seq in bf16 against 5.2e-6 in fp32 for the same snapshot |
| KL2 | Agreed with option (a), decided by Aniket 2026-11-28: no change to the fixed settings | Disclosed as a limitation. Aniket's measurement (smoke step 3, not recomputed by the Verifier): 7.8e-4 per token under bf16 autocast against 2.8e-5 in fp32, so about 96 % of the early training-time KL penalty is rounding noise. It applies equally to every arm; `eval/kl_train_vs_eval.csv` is reported per run |
| G9–G15, T1–T3 | Agreed as recorded in `docs/decisions.md` | Read from the documents only; the Verifier has not tested these settings independently. G12 stays provisional: gold-only RLOO must show ΔU > 0 before the rest of the grid runs |
| Part D | Agreed | Linear interpolation in √KL, first crossing, common support; non-reaching runs listed and never extrapolated |

## 3. New Part G — Confirmatory statistics (Verifier's code, `stats/`)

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

## 4. Disclosures the Verifier asks to add (Part E or a new "Known limits" section)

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

## 5. A7 — status of the independent checks at signing

| Check | Status on 2026-11-21 |
|---|---|
| 1 | Passes on the 3-step gold-only smoke run (384 rows; E = 0 there). The marker and hash formulas are verified against the conformance vectors only; check 1 is rerun on every main run and its result is reported per run |
| 2 | Passes on the smoke eval files: 8,000 samples, maximum difference 0. Rerun on a sample of each main run's final eval file |
| 3 | Passes |
| 4 | Not done. The 50 pairs are written by hand by Siddharth before the judge is run on any main-run output |
| 5 | This document |

## 6. Part F — Siddharth's dated predictions

Disclosure: these values were proposed by Siddharth's Claude agent on 2026-11-21, before any main
run existed, and adopted by Siddharth on 2026-11-28 without change.

| Member | Date | H1 gap (σ_U) | H2 shrinkage (%) | H3 | Notes |
|---|---|---|---|---|---|
| Siddharth Raj | 2026-11-28 | +0.15 (verdict: neither; 25 % chance Supported, 15 % Refuted, 20 % inconclusive by manipulation check) | GRPO 60 %; batch-std 15 % (verdict: Supported if the RLOO gap is positive) | Supported through the ΔU clause (Pareto 0.15 σ_U lower); excess duplicate rate below 5 % | Learning rate 1e-6 for 300 steps may move the policy too little for any arm to reach the marker tail; then H1 is inconclusive and H2 not applicable |

## 7. Scope and run order (decided by Siddharth 2026-11-28; needs Aniket's agreement)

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

## 8. Sign-off

| Member | Initials | Date | Commit SHA of `docs/prereg.md` |
|---|---|---|---|
| Siddharth Raj | | | |

## 9. Needs Aniket's agreement before signing

- G18 excess-rate amendment (§1). The builder's `dup_prev_rate_on_revisits` column is a per-row
  rate and is not the H3 quantity.
- The bridge rerun definition and the Tier 2–3 seed lists, to be entered in
  `configs/registry.yaml` with accounts.
- Hash constants for `configs/base.yaml`: `scale` 2.1526 (Gaussian) / 3.1266 (Pareto),
  `pareto_alpha` 1.5, `center` 0.
- The new Part G, the disclosures in §4, and the run order and cutoff in §7.
- Open question: is `per_seed_reads.csv` produced for the final-step read as well (needed for
  the H3 sensitivity analysis)?

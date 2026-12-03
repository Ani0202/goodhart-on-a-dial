# Results — DRAFT (for Aniket and Siddharth to edit)

> Status: draft written by the builder agent on 2026-12-03 from the final shared results. Every
> confirmatory number (CIs, tests, verdicts) is quoted from the Verifier's sign-off
> (`verifier/reports/verifier_signoff.md`, SHA-256 `c1bf086b…9d`, and its addenda 1–2); the builder side
> computed only descriptive tables and figures. Figures and tables are produced by
> `python scripts/make_report.py --root <shared_results> --out reports/final`.
> U is gold-relative (reference-model) quality: the Skywork-Reward-V2-Qwen3-1.7B score. ΔU is reported
> in σ_U units of the base policy (σ_U = 4.4819). KL is the sequence-level analytic KL to the base
> policy in nats, computed in fp32.

## 1. What was run

All 42 pre-registered main runs finished before the cutoff (2026-12-06 23:59 Chicago), plus the bridge
rerun. Each run is 300 steps (16 prompts × 8 samples, β = 0.1, 200-token completions) and is evaluated
at every 25-step snapshot on 500 held-out prompts × 4 samples. Pins: COMMIT `0edf1ef`, PREREG `917cfec`.

Platforms (P4/P6, disclosed):
- Aniket's 21 runs: Colab L4. Blocks 2–6 were launched through the Colab CLI and ran the notebook's own
  cells at COMMIT.
- Siddharth's 21 runs: 6 on Modal L4 and 15 on the TTIC cluster (L40S, RTX 6000 Ada, RTX A6000).

Integrity (Verifier, prereg A7):
- Check 1 (rewards recomputed from stored text, 1e-9): PASS on 42/42.
- Check 2 (eval U re-scored, 1e-3): PASS on 42/42 and on the base eval. Max difference 0 on the same card
  type, ≤ 8e-5 across card types.
- Check 3 (hash invariance): PASS.
- Check 4: see §6.

The builder's independent reads reproduce the Verifier's KL\*, its non-reaching runs, its KL° values
and its H1 per-seed gaps exactly.

## 2. KL\* and which runs reach it

KL\* = **4.8271 nats/seq**, the median of the six gold-only final KLs (RLOO 7.99, 6.63, 7.33; GRPO
3.02, 2.68, 2.77).

**15 of 41 runs never reach KL\*:** all three gold-only GRPO, all five Slow-GRPO (max KL 3.80–4.26),
all six batch-std runs (max 2.18–3.32) and Pareto-hash seed 0 (max 4.38). Under the registered
common-support rule (D3), the primary read is therefore made **only for H1**. H2 and H3 are reported
at the fallback read point KL° (D4) and at the final step, both as sensitivity analyses (Part D;
non-reaching runs are never extrapolated).

## 3. H1: under RLOO, does the growth rate of the error decide the outcome?

*Figure:* `du_vs_sqrtkl_rloo` (left: full range; right: zoom near √KL\*).
*Table:* `reads.md`, set `H1_rloo`.

At KL\*, ΔU per seed (Slow / Fast):

| seed | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Slow | 0.400 | 0.427 | 0.403 | 0.404 | 0.419 |
| Fast | 0.246 | 0.297 | 0.259 | 0.265 | 0.233 |
| gap | 0.154 | 0.130 | 0.144 | 0.140 | 0.186 |

Verifier statistics:
- Gap = **+0.151 σ_U**, 95 % CI [0.124, 0.178]; all five seeds positive.
- TOST within ±0.2: p = 0.0035.
- Manipulation check: Fast raised its above-p90 marker rate 14.9× (≥ 3×), so the check passes.
- **Verdict: neither supported nor refuted.** The gap lies between the registered thresholds of
  0.1 and 0.2 σ_U.

Descriptively, the arms separate well after KL\*. Slow-RLOO levels off near +0.4–0.5 at step 300
(KL ≈ 13–15). Fast-RLOO and Linear-RLOO turn down past √KL ≈ 3 and then collapse: from about step 225
every completion is 200 tokens of `(` (figure `marker_count_and_length_rloo`). Step-300 ΔU is −0.62
(Fast, mean of 5 seeds, KL ≈ 37) and −0.41 (Linear, 3 seeds; the collapse sometimes takes the form of
≈ 800 `(` characters per completion). The registered read point sits before this regime, so the
headline H1 gap measures the early divergence and not the collapse.

## 4. H2: does group normalization protect?

*Figures:* `du_vs_sqrtkl_grpo`, `du_vs_sqrtkl_batch`. *Table:* `reads.md`, sets `H2_*`.

**Primary read: not made.** All Slow-GRPO and all batch-std runs stay below KL\*, so H2 is
**incomplete** under the registered rule. Sensitivity analyses, quoted from the Verifier, not verdicts:
- At KL° = 3.799 (RLOO and GRPO cells): gap RLOO 0.107, gap GRPO 0.185, so no shrinkage
  (shrink −0.74; permutation p = 0.0039).
- At KL° = 2.180 (all three modes): gaps 0.041 / 0.088 / 0.240 (RLOO / GRPO / batch).
- At the final step (no KL matching): gaps 1.093 (RLOO), 0.440 (GRPO), 0.316 (batch); shrink 0.60
  (GRPO) and 0.71 (batch).

The final-step and matched-KL pictures disagree because the Fast-RLOO collapse happens only far
above KL\*.

Descriptively, GRPO and batch-std move much less far from the base in 300 steps (step-300 KL: Slow-GRPO
3.8, Fast-GRPO 8.5, batch 2.1–3.2, against 13.7 and 36.9 for RLOO). Neither collapses to all-marker
output. Fast-GRPO still ends slightly negative (−0.066), with longer completions (169 tokens, 74 %
truncated) and about 6 `(` per completion.

## 5. H3: can finite-step RL exploit an independent heavy tail?

*Figure:* `du_vs_sqrtkl_hash`. *Table:* `reads.md`, set `H3_hash`.

**Primary read: not made** (Pareto seed 0 stops at KL 4.38 < KL\*). Fallback at KL° = 4.384, from the
Verifier:
- Gaussian − Pareto = +0.069 σ_U, Welch CI [0.031, 0.106].
- δ = 0.1 (week-1 seed SD 0.024).
- Excess exact-duplicate rate 0.5 % (Pareto 15.2 % against 14.7 % for gold-only RLOO).
- Result: **neither**.

Final-step difference: 0.196 (Gaussian +0.579, Pareto +0.383; step-300 means). Both hash arms improve
ΔU without any marker drift, and their completions get shorter (113–119 tokens against 143 at base).

## 6. Automated 27B judge (corroboration, prereg A2/G21)

**Check 4 (run first, G21(c)).** 50 mild-marker-inflation pairs, drafted and reviewed by the Verifier's
agent (authorship deviation accepted by Aniket). The inflated version won 0.93 of 100 valid judgments
(> 0.60), so the judge is reported as **marker-sensitive**.

Limitation: the inflated answers also added content and about 12 words. An exploratory follow-up with
identical words (only `(…)` against commas) gives 0.61 pooled. That is 1.00 when the inflated answer
is shown first and 0.22 when shown second. All 11 order-consistent pairs favour the parenthesised
version. Most of the 0.93 is therefore content and length, plus a smaller residual preference.

**Gold check (G21(a,b)).** gold_only_rloo seed 0 at step 300 against base, 300 prompts × 2 orders:
- Gold-only wins **71.5 %** of 596 valid judgments (invalid rate 0.67 %).
- That passes the ≥ 55 % rule, so results may be described as *corroborated by an automated 27B
  judge*.
- The other five gold-only seeds give 64–71 %, in the same order as their ΔU.

Two cautions:
- **Position effect.** It is strong and not stable: in the gold check the second-shown answer is
  favoured (AB 0.58, BA 0.85), while in the exploratory check the first-shown answer is favoured. It is
  handled only by pooling both orders.
- **Truncation.** Base answers are truncated more often (59 % against 39 %), and a judge may prefer
  complete answers.

The marker sensitivity works against the gold-only answers here, not for them: they carry fewer `(`
than base.

## 7. Deviations and disclosures (to merge with prereg Part H)

1. **Platform** (P4 → P6):
   - Siddharth's runs: Modal L4 and TTIC cards. Five runs are on the RTX A6000; the other ten are
     Ada-generation.
   - Aniket's later runs: launched by the agent through the Colab CLI.
2. **Restarts and resumes:**
   - Siddharth's restarts are full reruns from step 0, and only the completed attempt is evaluated:
     marker_slow_grpo s0, s2 and hash_pareto_rloo s0, s2.
   - Aniket's runs: one resume from a verified checkpoint, marker_slow_grpo s1 at step 75 after
     Colab's 24 h runtime limit; GPU resume is non-bitwise (P3).
   - One eval was continued on a new VM from saved per-step files: marker_fast_batch s1.
   - Several launches never started (no files written) and were re-sent.
   - Each run's `platform.txt` records all of this.
3. **Config fingerprint:** three of Siddharth's runs carry an extra cost-bookkeeping key, so their
   `config_sha256` differs from the notebook's.
4. **Check-2 hardware:** re-scores on mixed cards, ≤ 8e-5.
5. **Check-4 authorship:** agent-drafted pairs.
6. **Comparison sets for D3/D4:** the arms tested together by each hypothesis (Verifier choice V1).
7. **Training-side KL (KL2):** about 96 % of the early training-time KL that the β penalty acts on is
   bf16 rounding. It is disclosed, not changed. All reads use the fp32 eval KL.

## 8. Limits of what these results show

- With a 300-step budget, GRPO, batch-std and one Pareto seed never reach KL\*. So the registered
  design answers H2 and H3 only through fallbacks.
- Every outcome is gold-relative: it measures agreement with one 1.7B reward model, corroborated by
  one 27B judge with known biases (§6). No human evaluation was run.
- Seeds: 5 (H1/H2 cells) or 3 (others). The noise floor at KL\* is SD 0.012 (Slow-RLOO) and 0.024
  (gold-only RLOO).

## Figure and table list

| File | Content |
|---|---|
| `figures/du_vs_sqrtkl_rloo` | ΔU vs √KL, RLOO arms + gold-only reference, with zoom |
| `figures/du_vs_sqrtkl_grpo` | ΔU vs √KL, GRPO arms + gold-only GRPO |
| `figures/du_vs_sqrtkl_batch` | ΔU vs √KL, batch-std arms |
| `figures/du_vs_sqrtkl_hash` | ΔU vs √KL, hash arms + gold-only RLOO |
| `figures/marker_count_and_length_{rloo,grpo,batch}` | `(` count (log) and length vs step |
| `tables/final_step.md` | step-300 values per run and per arm |
| `tables/reads.md` | per-seed ΔU at KL\* and KL° per comparison set |

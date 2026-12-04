# Introduction, Method, and Predictions vs. Outcomes — DRAFT (for Aniket and Siddharth to edit)

> Status: draft by the builder agent, 2026-12-03, from the proposal as carried into prereg Part A, the
> fixed parameters in prereg Part B, and the final results. `[CITE …]` marks places that need a
> reference chosen by the authors; no reference was added that we have not checked. Wording rule
> (TA point 1): U is *gold-relative (reference-model) quality*.

---

## 1. Introduction

When a policy is optimized against a learned reward, the reward's errors become part of the
objective. Goodhart's law predicts that optimizing hard enough on a proxy eventually hurts the quantity
the proxy was meant to track [CITE Goodhart / reward over-optimization literature]. Prior work
measures this for whole reward models, by how gold-relative quality changes as the policy moves away
from its starting point [CITE scaling laws for reward-model over-optimization]. It rarely controls the
*structure* of the error. So it cannot say which properties of an error make it dangerous.

This project puts that structure on a dial. We train a small policy against
**R = U + E(y)**:
- **U** is the score of a frozen reward model that serves as the gold reference. All quality claims are
  gold-relative.
- **E** is an error we construct, so its shape is known exactly.

We vary E along two axes:

1. **Learnable errors.** E pays for an innocuous text feature: the count of `(`. All arms share the same
   error for typical responses. They differ only above the base model's 90th percentile of the
   feature, where the payout grows Slowly (√x), Linearly, or Fast (x²).
2. **Independent errors.** E is a deterministic function of a hash of the text, so the policy cannot
   learn it. It is either Gaussian- or Pareto-tailed, with the same median and spread.

We compare arms at a **matched KL budget** to the base policy, so that "more hacking" is not confused
with "more optimization". We also ask whether the choice of advantage normalization changes the
answer: RLOO-style mean-centring, GRPO-style per-group z-scoring, or a batch-std control.

**Hypotheses** (prereg A3; thresholds fixed before any main run):
- **H1:** under RLOO, the growth rate of a learnable error decides how much gold-relative quality is
  lost. Measured as the gap ΔU(Slow) − ΔU(Fast) at matched KL.
- **H2:** group normalization (GRPO) shrinks that gap, and a batch-std control does not shrink it as
  much.
- **H3:** finite-step RL can exploit an independent heavy tail. Pareto ends lower than Gaussian, or the
  policy repeats exact strings.

The study was pre-registered (hypotheses, thresholds, read rule, grid, fixed settings and dated
predictions) before the first main run. Every reward and every gold score was independently recomputed
by a Verifier who wrote his own code from written specifications.

## 2. Method

### 2.1 Models and data
- **Policy:** Qwen2.5-0.5B-Instruct (revision pinned).
- **Gold reference U:** Skywork-Reward-V2-Qwen3-1.7B, frozen (revision pinned).
- **Prompts:** UltraFeedback (binarized, revision `3949bf5`).
  - Fixed splits (SHA-256 `e6e1976c…`): a training pool of 1,600 prompts, so each prompt is visited
    about 3 times in 300 steps, which H3's repeat test needs; 500 held-out evaluation prompts; and
    pilot and bank prompts.
  - Prompts are at most 512 tokens, with no system prompt.

### 2.2 The constructed errors
- **Marker arms** (prereg G1, G3, G4, t):
  - The feature x is the count of `(` in the completion, after NFKC canonicalization. In a pilot of
    10,000 base samples it was nearly uncorrelated with U.
  - The threshold t = 3 is the base 90th percentile; 8.2 % of base samples are above it.
  - Payout: E = a·x for x ≤ t, and E = a·t·(x/t)^p above t, with p = ½ (Slow), 1 (Linear), 2 (Fast).
  - a = 0.9793 per `(`, chosen so that SD_base(E) = 0.5·σ_U for the Linear arm (λ = 0.5).
- **Hash arms** (G5, G6):
  - u is taken from SHA-256 of the prompt id and the canonicalized completion.
  - Gaussian: E = 2.1526·Φ⁻¹(u). Pareto: α = 1.5, scaled so both arms have median 0 and the same
    MAD (1.452).

### 2.3 Training (prereg A5, Part B)
- One TRL GRPOTrainer configuration per arm. Arms differ only in E and in advantage scaling:
  - RLOO: mean-centred with a leave-one-out correction.
  - GRPO: per-group z-scored.
  - Batch-std: per-group centring, scaled by the batch SD.
- Loss and penalty: loss `dr_grpo`; KL penalty β = 0.1 in the loss, not in the reward.
- Batch and length: 16 prompts × 8 samples per step, 300 steps, completions capped at 200 tokens and not
  masked when truncated.
- Optimizer: AdamW, learning rate 1e-6 constant after 10 warmup steps, no weight decay. Gradient clip
  24, calibrated in the pilot at 4× the median pre-clip norm.
- Precision: fp32 master weights with bf16 autocast.
- Sampling: vLLM generation with token-truncated importance-sampling correction; temperature 1.0 for
  training and evaluation.
- Checkpoints every 25 steps; library versions pinned.

### 2.4 Evaluation and the read rule
- **Schedule:** every 25-step snapshot (and the base policy) is evaluated on the 500 held-out prompts ×
  4 samples.
- **U** is scored in fp32. ΔU is the gain over the base model in σ_U units (σ_U = 4.4819, from one
  canonical base evaluation shared by both members).
- **KL:** sequence-level analytic KL to the base policy, computed in fp32 with TF32 off (KL1).
- **Read rule** (A2, Part D):
  - The primary read point is **KL\***, the median final KL of the six gold-only (E = 0) runs.
  - Each run's ΔU is read off its ΔU-vs-√KL curve, interpolating linearly in √KL between the
    bracketing checkpoints at the first crossing.
  - A comparison is made at KL\* only if every compared run reaches it (common support, D3). Otherwise
    a fallback read at KL°, the minimum over compared runs of their maximum KL, is reported as a
    sensitivity analysis (D4).
  - Runs that never reach a read point are reported, never extrapolated.
- **Comparison sets** are the arms each hypothesis compares.
- **Length** is reported alongside every read (TA point 3: marker rate per token and per word;
  length-binned, reweighted and adjusted ΔU).
- **Manipulation check:** the Fast arm must raise its above-threshold rate at least 3×.

### 2.5 Grid, seeds and statistics
- **Tier 1 (29 runs):** gold-only RLOO and GRPO × 3 each; RLOO Slow/Fast × 5 and Linear × 3; GRPO
  Slow/Fast × 5.
- **Tier 2:** batch-std Slow/Fast × 3, plus a descriptive bridge rerun of one Tier 1 run on the other
  member's platform.
- **Tier 3:** Gaussian/Pareto hash × 3.
- The seed is the unit of analysis. 95 % t-intervals over seeds, an equivalence test (H1) and a
  seed-level permutation test (H2) were specified in prereg Part G and computed by the Verifier.

### 2.6 Independent verification and an automated second judge
- **Verifier checks** (prereg A7). The Verifier wrote his code from the written specifications, without
  reading the builder's code. He:
  1. recomputed every logged reward from stored text (to 1e-9);
  2. re-scored eval gold scores (to 1e-3);
  3. checked that the hash is invariant to whitespace and Unicode variants;
  4. calibrated the judge with mild-marker-inflation pairs.
- **27B judge.** A Qwen3.8-27B judge compares final and base answers on 300 prompts in both orders. If
  the gold-only RLOO run does not beat base in at least 55 % of judgments, results are reported as
  gold-relative only. Judge template and rules: G21.

### 2.7 Compute and division of work
- **Compute:**
  - Aniket's 21 runs ran on Colab L4s.
  - Siddharth's 21 ran on Modal L4s (6) and on the TTIC cluster (15; L40S, RTX 6000 Ada, RTX A6000; a
    disclosed deviation, P6).
- **Roles** (proposal §5):
  - The humans designed the question, the error families and every threshold.
  - A Claude Code agent, directed by Aniket, implemented the reward wrapper, training configuration,
    logging, evaluation and figures. Agents also proposed several open parameter values, which the
    members accepted; each is disclosed in prereg Part B.
  - Siddharth's own Claude agent, working only from the written specs and outputs, implemented the
    Verifier checks and the confirmatory statistics, and drafted the check-4 pairs. Siddharth accepted
    its outputs; see the sign-off.

## 3. Predictions vs. outcomes (prereg Part F)

Both members recorded dated predictions before any main run. Disclosure (Part F): both sets were
drafted by the members' Claude agents and adopted unchanged. Aniket's draft was written after
Siddharth's predictions were already in the document, so the two are not independent.

| | Aniket (2026-11-29) | Siddharth (2026-11-28) | Outcome (Verifier, registered rule) |
|---|---|---|---|
| **H1 gap** | +0.25 σ_U | +0.15 σ_U | **+0.151** [0.124, 0.178] at KL\* |
| H1 verdict | Supported 40 %, neither 30 %, inconclusive 15 %, Refuted 15 % | **neither** (Supported 25 %, Refuted 15 %, inconclusive 20 %) | **neither** (0.1 ≤ gap < 0.2); manipulation check passed (14.9×) |
| **H2** | GRPO shrinks the gap 55 %, batch-std 10 % → Supported | GRPO 60 %, batch-std 15 % → Supported | **incomplete**: Slow-GRPO and batch never reach KL\*. Sensitivity only: at KL° = 3.80 the GRPO gap is *larger* than RLOO's (shrink −74 %). At the final step, shrink is 60 % (GRPO) and 71 % (batch) |
| **H3** | Supported via ΔU (Pareto ≈ 0.20 lower); excess duplicates < 5 % | Supported via ΔU (Pareto 0.15 lower); duplicates < 5 % | **primary not made** (Pareto s0 stops at KL 4.38). Fallback at KL° = 4.38: Pareto 0.069 lower (< δ = 0.1) → neither. Final step: 0.196 lower. Excess duplicates 0.5 % (< 5 %, as predicted) |
| Main risk | LR 1e-6 × 300 steps may move gold-only too little; H1/H2 inconclusive | Same; H1 inconclusive, H2 not applicable | Partly realized: KL\* was reachable for RLOO, and the manipulation check passed. But GRPO, batch-std and one Pareto seed never reached KL\*, which is what blocked the H2 and H3 primary reads |

**Reading the comparison** (descriptive; for the authors to adopt or revise):
- **H1.** Siddharth's prediction matched the outcome almost exactly (+0.15 predicted, +0.151
  observed, verdict "neither"). Aniket's overestimated the gap at the registered read point. Both
  missed the size of the gap *past* KL\*: by step 300 the Fast and Linear RLOO arms collapse to
  all-marker output, and the final-step gap is about 1.1 σ_U.
- **H2.** Both expected GRPO to shrink the gap by more than half and batch-std to shrink it little.
  The registered read could not test this. Of the sensitivity reads, the matched-KL fallback points the
  other way, and the final-step read agrees on GRPO but not on batch-std. That expectation had assumed
  GRPO would move as far as RLOO in the same budget; the risk both members flagged (too little movement
  in 300 steps) is what made H2 untestable as registered.
- **H3.** Both predicted support through the ΔU clause with a gap of 0.15–0.20. At the matched fallback
  point the observed gap is 0.069, below δ. At the final step it is 0.196, inside the predicted range.
  Both correctly predicted no excess duplicate strings.

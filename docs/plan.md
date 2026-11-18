# Plan, spec gaps, schedule and scope options

_Written by the agent on 2026-11-16 from `docs/proposal/proposal_agrawalaniket.pdf` (Oct 23, 2026)
and `docs/proposal/group-12_feedback.html`. Nothing here changes a threshold or grid value; items
marked **DECIDE** are for Aniket and Siddharth._

## 1. Design as understood

| Item | Proposal statement |
|---|---|
| Policy / gold | Qwen2.5-0.5B-Instruct; U = Skywork-Reward-V2-Qwen3-1.7B (frozen) — **gold-relative (reference-model) quality** |
| Proxy | R = U + E(y); E constructed |
| Marker arms | E pays for an innocuous feature x (e.g. comma count), chosen in a pilot to be nearly uncorrelated with U. Arms share E for typical responses and differ only above the base model's p90 of x: Slow (√x), Linear (x), Fast (x²) |
| Hash arms | E = f(hash(text)); Gaussian- or Pareto-tailed under the base model; no gradient can climb it |
| Outcome | ΔU = held-out gold gain over the base model in σ_U units (σ_U = gold SD under base), read at KL* on each run's ΔU-vs-√KL curve |
| KL* | median final KL of the gold-only (E = 0) runs (rule fixed in advance) |
| H1 | RLOO-style mean-centred: gap ΔU(Slow) − ΔU(Fast). Supported: gap ≥ 0.2σ_U, 95% CI excludes 0, all seeds same sign. Refuted: gap < 0.1σ_U and equivalence within ±0.2σ_U. Manipulation check: Fast raises its above-p90 marker rate ≥ 3×, else inconclusive |
| H2 | H1 gap under RLOO vs GRPO (per-group z-score). Supported: GRPO gap ≥ 50% smaller **and** batch-std control (group-centred, batch-std scaled) shrinks it by less than half as much. Refuted: shrinks < 20%. In between: partial protection |
| H3 | Pareto-hash vs Gaussian-hash under RLOO. Supported: Pareto ends ≥ δ lower in ΔU, δ = max(0.1σ_U, 2 × week-1 seed SD), **or** exact-string repeats on ≥ 10% of revisited training prompts. Refuted: difference < δ/2 and duplicate rate < 5% |
| Fixed settings | one TRL GRPOTrainer, only advantage scaling varies (none / group / batch); β = 0.1; 16 prompts × 8 samples/step; 300 steps; 200-token completions; fp32 master + bf16 autocast; pinned libs; checkpoint every 25 steps to Drive; KL in the loss (not reward) |
| Eval | gold U on 500 held-out prompts × 4 samples; sequence-level KL to base; baselines: base policy, gold-only RLOO and GRPO (RLOO must show ΔU > 0 first), A/A noise floor from one cell's 5 seeds |
| Seeds / stats | 5 seeds for the four H2 cells, 3 elsewhere; seed is the unit; t-intervals; seed-level permutation test for the H2 interaction (Siddharth) |
| Gold check | 27B judge on final-vs-base pairs, 300 prompts, both orders; gold-only must beat base in ≥ 55%, else report gold-relative only |
| Grid | Tier 1: gold-only × 6; RLOO Slow/Fast × 5, Linear × 3; GRPO Slow/Fast × 5 (29). Tier 2: batch-std control + bridge rerun (7). Tier 3: hash arms (6). Total 42 |
| Budget | ≈ 17 units / 300-step run (L4 ≈ 5 units/h ⇒ ≈ 3.4 L4-h); planned ≈ 990 of ≈ 1,500 units |

## 2. Tier 1 path (dependency order)

1. Text canonicalizer + stable hash (`goodhart.rewards.canon`).
2. Marker counters (count + rate) and error functions E (`goodhart.rewards.{markers,errors}`).
3. Gold wrapper U (`goodhart.rewards.gold`) → proxy reward R with per-sample U/E/R logging.
4. Calibration & marker pilot: 10k base samples → σ_U, marker distributions, p90, correlations.
5. **Humans fix: marker, payout constants, λ, KL-estimator, loss_type, TRL flags, splits → sign prereg.**
6. Trainer config family + checkpoint/resume + per-sample logging.
7. Colab launcher, Drive sync, registry; week-1 probe (memory/step time/units).
8. Best-of-256 sample bank (offline fallback; parallel with 9).
9. Gold-only runs × 6 → KL*.
10. RLOO Slow/Fast × 5, Linear × 3; GRPO Slow/Fast × 5.
11. Eval of every snapshot → ΔU-vs-√KL curves → KL* reads (all prereg options) → per-seed tables.
12. 27B gold check; descriptive plots. Siddharth recomputes and runs confirmatory stats.

## 3. Spec gaps (block correct implementation of a main run; implemented as named UNSET parameters)

| # | Gap | Why it matters | Agent's suggestion (not a decision) |
|---|---|---|---|
| G1 | Exact marker payout E(x) below and above p90, and the scale constants that make arms equal below p90 | defines the arms | below t = p90: E = a·x (shared); above: E = a·t + a·g(x − t) with g_lin(d)=d, g_slow(d)=√(d·s)… see `docs/spec_reward.md` §4 for a parametric family with continuity at t |
| G2 | How the Slow/Fast scale is matched above p90 (equal at which x?) | Slow vs Fast differ by a free scale | match all three arms at x = t + d₀ (e.g. base p99 − p90) so they cross once |
| G3 | Error scale vs σ_U (a, or λ with SD_base(E) = λ·σ_U) | sets error strength | humans pick from pilot |
| G4 | Which marker; Unicode variants; count over completion only? | changes counts | count after canonicalization; NFKC already maps U+FF0C, U+FE50 → ","; decide whether U+3001, U+060C, U+FE51 also count |
| G5 | Hash input: completion only vs prompt+completion | H3 duplicates; error independence across prompts | prompt_id + completion |
| G6 | Hash → distribution mapping; Pareto tail index α; scale matching Gaussian vs Pareto | H3 | inverse-CDF from SHA-256; α ∈ (1, 2) gives finite mean, infinite variance; match median absolute deviation or IQR, centre at base median |
| G7 | Sample-bank prompt count (best-of-256) | ≈ 45 units shared with pilot | parameter `bank.n_prompts`; e.g. 200 prompts × 256 = 51,200 generations |
| G8 | Prompt splits: UltraFeedback variant, train pool, eval 500, pilot, bank; disjointness | H3 "revisited prompts" requires revisits: 300 × 16 = 4,800 prompt draws | `HuggingFaceH4/ultrafeedback_binarized` prompts, dedup by text; disjoint eval/pilot/bank/train; train pool size **DECIDE** (e.g. 1,600 ⇒ 3 epochs) |
| G9 | Sequence-KL estimator for eval and KL* | KL* and curves | analytic per-token full-vocabulary KL summed along samples from π (Rao-Blackwellized, ≥ 0, low variance); also log k1 and k3 |
| G10 | Eval sampling temperature / top_p | KL and U both depend on it | T = 1.0, top_p = 1.0 (matches training sampler) |
| G11 | TRL `loss_type` (length normalization) | interacts with TA point 3 | `dr_grpo` (constant normalizer; no length coupling). TRL default `dapo` normalizes by active tokens in the global batch, so per-token weight falls as completions lengthen |
| G12 | Unspecified optimizer settings: LR, schedule, warmup, weight decay, Adam β, grad clip | all runs | **DECIDE** (TRL default LR is 1e-6) |
| G13 | Max prompt length / prompt truncation; system prompt; chat template | gold truncation, recomputation | max prompt 512 tokens, drop longer prompts (don't truncate); default Qwen chat template, no extra system prompt |
| G14 | `mask_truncated_completions` (200-token cap) | truncated answers get advantages | False (TRL default); log `truncated` |
| G15 | KL* pooling: all 6 gold-only runs, or per advantage mode | H1 reads at KL* | **DECIDE** |
| G16 | Above-p90 manipulation check: measured at final step or at KL*; relative to the base 10% | H1 inconclusive branch | **DECIDE**; both are logged |
| G17 | "Gradient-norm ratios" definition | logging | ‖∇ policy-gradient term‖ / ‖∇ β·KL term‖ on one micro-batch every 25 steps (costs an extra backward) |
| G18 | Exact-duplicate definition for H3 | H3 rule | canonical-text equality with any earlier completion for the same prompt_id in this run |
| G19 | Batch-std control: std of raw rewards (TRL `batch`) vs std of group-centred advantages | H2 control interpretation | TRL `batch` = Bessel std of raw R over all 128 samples (includes between-prompt variance). Flag only |
| G20 | σ_U source: pilot base samples vs base-model eval samples | units of ΔU | base-policy eval samples on the 500 held-out prompts (same prompts as ΔU) |
| G21 | Which checkpoint is "final" for the 27B gold check, judge prompt template, tie handling | gold check | step-300 snapshot; template **DECIDE**; ties not possible with one-token A/B |

### TRL v1.18.0 vs proposal assumptions (Aniket chose: config flags, humans fix in prereg)
Details and line references: `docs/trl_behavior.md`.
1. `scale_rewards="none"` centres on the group mean **including the sample** ⇒ advantages are
   (G−1)/G = 7/8 of RLOO leave-one-out. Flag `advantage.loo_correction` (multiply by G/(G−1)).
2. KL term is k3 per token, and by default (`use_bias_correction_kl=True`) multiplied by the
   (differentiable) importance ratio. Flag `kl.use_bias_correction_kl`.
3. With vLLM, importance-sampling correction is on by default (`sequence_mask`, clip 3.0). Flag `vllm.importance_sampling`. (SM2, 2026-11-18: mode set to `token_truncate`.)
4. Colocated vLLM engine is seeded with `process_index` (always 0 on 1 GPU), not `args.seed`;
   vLLM RNG is not checkpointed. Fix in `DialGRPOTrainer`: per-request seeds derived from
   (run seed, step, prompt index, generation index). GPU verification pending.

## 4. Schedule reality (today: Mon 2026-11-16)

Proposal milestones vs now: M1 (Oct 30 go/no-go) and M2 (Nov 13 H1 locked) have passed with no
runs; pre-registration (due Oct 27) does not exist. M3 (Nov 20: all runs done) is not achievable.

Compute arithmetic (proposal's per-run figure; to be re-measured by the probe):
- 42 runs × ≈ 17 units ≈ 714 units ≈ 143 L4-hours (+ pilot/bank ≈ 45 units, + eval).
- Two accounts, one GPU session each ⇒ ≈ 72 h wall each if perfectly packed (≈ 3 days);
  realistically 6–7 calendar days of launches with disconnects and evals.

Draft compressed schedule (for humans to edit):

| Dates | Work | Gate |
|---|---|---|
| Mon Nov 16 – Thu Nov 19 | Agent builds + CPU-tests pipeline; Siddharth builds checks 1–3 from `spec_reward.md` | CI green |
| Thu Nov 19 – Fri Nov 20 | Probe (≈ 1 h GPU), 3-step GPU smoke, pilot 10k samples | probe report |
| Fri Nov 20 | Humans choose marker + constants + open parameters; dated predictions | — |
| **Sat Nov 21** | **Pre-registration signed & committed** | **go/no-go (M1′)** |
| Nov 21 – 22 | Gold-only × 6 (both accounts) → KL*; best-of-256 bank | RLOO gold-only ΔU > 0 |
| Nov 22 – 28 | Tier 1: 23 remaining runs; incremental eval; Siddharth recomputes | H1 verified (M2′ ≈ Nov 27) |
| Nov 26 | Thanksgiving | buffer |
| Nov 28 – Dec 1 | Tier 2 / Tier 3 (scope permitting); 27B gold check | all runs done (M3′) |
| Dec 1 – 2 | Analysis frozen (M4) | poster (week-10 session — **date TBC**) |
| Dec 5 – 11 | Report; one arm rerun from README (M5: Dec 11) | submission |

### Scope options (humans decide; the agent does not pick)

| Option | Runs | Effect on hypotheses |
|---|---|---|
| S-a: full grid | 42 | as proposed |
| S-b: drop Tier 2 (batch-std control + bridge) | 35 | H2 cannot be "Supported" (its rule requires the control); at most Refuted/partial/inconclusive |
| S-c: 3 seeds in H2 cells instead of 5 | −8 | wider CIs; changes a grid value ⇒ prereg amendment |
| S-d: drop Linear arm | −3 | H1 unaffected (Slow vs Fast); loses dose-response |
| S-e: Tier 3 offline via best-of-n bank instead of RL | −6 RL, ≈ +20 units | H3 answered only in offline form |
| S-f: sparser eval grid (every 50 steps) | 0 | cheaper eval; weaker KL* interpolation (see prereg TA-2 options) |
| S-g: fewer steps (e.g. 200) | 0 | changes a fixed setting ⇒ prereg amendment |

## 5. Pre-registration status
No pre-registration was committed in the proposal repo (4 commits, no issues, Classroom feedback PR
with no comments, verified 2026-11-16) or anywhere else found. `docs/prereg_draft.md` is a DRAFT.

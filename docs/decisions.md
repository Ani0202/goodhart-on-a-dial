# Decision record

On **2026-11-16** Aniket accepted the agent's recommendations for the open parameters ("for the
decisions, we will go with what you recommend"). This file records each value and its rationale.
These are the **agent's recommendations, accepted by Aniket**, and must be disclosed as such in the
report (proposal §5 says the humans set every threshold). The hypothesis thresholds, the grid and
the fixed settings are untouched.
**Siddharth's sign-off is still required** (the prereg needs both members), and he owns the
Tier 2–3 parameters, so those are marked *pending Siddharth*. Nothing here is binding until
`docs/prereg.md` is signed and committed.

| ID | Parameter | Value | Rationale | Status |
|---|---|---|---|---|
| G1 | Marker payout form | `anchored_power`: E = a·x up to t; above t, E = a·t·(x/t)^p with p = ½, 1, 2 | literal reading of "grows Slowly (√x), Linearly or Fast (x²)"; continuous at t; slow ≤ linear ≤ fast above t; no extra constant d0 | accepted |
| G2 | Matching point d0 | not used | `anchored_power` needs none | accepted |
| G3 | Slope a (error scale) | **pending pilot**: set from σ_U | needs measured σ_U and marker distribution | pending pilot |
| G4 | Marker, Unicode variants | **pending pilot**: candidate with the smallest abs(partial r(count, U \| length)), enough mass above p90, and a low correlation with length (TA 3) | data-dependent | pending pilot |
| t | Threshold | base p90 of the chosen marker count (pilot) | proposal | pending pilot |
| G5 | Hash input | `prompt_id + U+001F + canon_hash(completion)` | errors independent across prompts; an exact repeat gets the same E (H3) | pending Siddharth (Tier 3) |
| G6 | Pareto α; scale matching | α = 1.5 (finite mean, infinite variance); match the median absolute deviation of the Gaussian arm; centre at the base median; scale set from σ_U | Kwa et al.'s heavy-tail regime with a finite mean | pending Siddharth (Tier 3) |
| G7 | Bank prompts | 200 (× 256 = 51,200 base samples) | fits the ≈45-unit pilot+bank budget; confirm after the probe measures throughput | accepted (provisional) |
| G8 | Splits | UltraFeedback binarized @ `3949bf5`; eval 500 (test_prefs); train pool 1,600 (300 × 16 = 4,800 draws ⇒ ≈ 3 visits per prompt, which H3 needs); pilot 2,500 prompts × 4 = 10k; bank 200. `scripts/make_splits.py --train-size 1600 --pilot-prompts 2500 --bank-prompts 200 --max-prompt-tokens 512` (seed 20261116) → splits SHA-256 `e6e1976caf5b909e882715710c35b9f761569648f0dd6b85c093741743f2a889` (generated locally 2026-11-17; the notebook regenerates it on Colab and refuses a mismatch) | disjoint, deduplicated | accepted |
| G9 | Primary KL estimator | analytic per-token KL summed along samples | unbiased, ≥ 0, lowest variance; k1 and k3 are also reported | accepted |
| G10 | Sampling temperature | 1.0 for training and eval (top_p 1, top_k 0, repetition penalty 1) | samples from the model distribution, so KL is of the actual policy | accepted |
| G11 | `loss_type` | `dr_grpo` | constant normalizer, so no coupling of update size to length (TA 3); sequence-sum objective, as in REINFORCE/RLOO | accepted |
| G12 | Optimizer | AdamW (fused), LR 1e-6, constant with 10 warmup steps, weight decay 0, grad clip 1.0, β1 = 0.9, β2 = 0.999 | TRL/HF defaults scale. **Provisional:** the proposal requires gold-only RLOO to show ΔU > 0 before the main grid. If it doesn't move in the probe/baseline, the humans revisit LR before signing | accepted (provisional) |
| G13 | Prompt length; system prompt | ≤ 512 policy tokens (longer prompts dropped); no system prompt | the gold never needs truncation | accepted |
| G14 | `mask_truncated_completions` | false (truncation is logged) | keeps the 200-token cap as the only length constraint | accepted |
| G15 | KL\* pooling | all 6 gold-only runs | literal proposal text | accepted |
| G16 | Manipulation-check read point | final checkpoint (primary), also reported at KL\* | fully observed, needs no interpolation | accepted |
| G17 | Gradient-norm ratio | ‖∇PG‖ / ‖∇β·KL‖ on the first micro-batch every 25 steps | as implemented | accepted |
| G18 | Duplicate rule (H3) | a revisit event of a prompt "repeats" if any of its 8 completions equals (canonical text) a completion from an earlier visit; rate = repeats / revisit events | per-prompt reading of "repeats exact strings on ≥ 10% of revisited training prompts" | pending Siddharth (H3) |
| G19 | Batch-std control | TRL `batch` (std of raw batch rewards) | literal match to the proposal | pending Siddharth (Tier 2) |
| G20 | σ_U source | base-policy samples on the 500 eval prompts | same prompts as ΔU | accepted |
| G21 | Judge template | `goodhart.judge.harness.TEMPLATE` (`draft-v1`), both orders, one token | — | accepted |
| Part D | KL\* read rule | primary: linear in √KL between bracketing checkpoints, first crossing, common-support restriction; sensitivity: last crossing and KL° fallback; non-reaching runs reported, never extrapolated | TA 2 | accepted |
| Part E | Length analyses | marker rate per token and per word; length-binned, length-reweighted, length-adjusted ΔU as sensitivity | TA 3 | accepted |
| Part C | Human eval | run it if time allows after M3; design as drafted | TA 1 | accepted (optional) |
| T1 | LOO correction | on: TRL `none` × G/(G−1) = exact RLOO | makes "RLOO-style" exact at no cost | accepted |
| T2 | KL bias correction | on (TRL default) | unbiased reverse-KL gradient (Tang & Munos [13]) | accepted |
| T3 | vLLM importance-sampling correction | on: `sequence_mask`, clip 3.0 (TRL default) | guards against vLLM-bf16 vs trainer-fp32 mismatch | accepted |
| T4 | Per-request vLLM seeds | on | gives seed-dependent, distinct samples per request (probe: within-group distinct 1.0). **No exact-resume claim on GPU** (see P3) | accepted |
| P1 | L4 fallback after the micro-16 OOM | L4, 1.7B gold, **micro-batch 8** (16 accumulation steps, so still 128 samples per optimizer step). Disclosed as a deviation from the A8 order (A100 → 0.6B gold → smaller micro-batch): it skips the A100 rung | keeps the 1.7B gold and the objective; cheapest rung that runs. Probe round 2 (worst case: longest prompts, all completions 200 tokens): vLLM 0.3 left 0.18 GiB of 22.03, too thin; **vLLM `gpu_memory_utilization` 0.2** peaked at 19.78 GiB (2.26 GiB spare) with no measured slowdown; micro 4 barely helped (21.62 GiB). vLLM 0.2 chosen by Aniket | accepted 2026-11-17 (micro 8 + vLLM 0.2) |
| P2 | Gold precision vs check (2) | training reward U in bf16 batch 16 (as logged); the **confirmatory eval U** (`eval/samples_step_*`) scored offline in **fp32** (`eval.gold_dtype`, recorded in `eval/gold_scoring.json`); check (2)'s 1e-3 applies to the eval U | probe: bf16-b16 vs fp32-b1 p99 0.108, about 100× the 1e-3 target; fp32 for training would not fit the L4 headroom. Round 2: fp32 batch 16 vs batch 1 p99 2.8e-5 (max 3.6e-5), so eval batch 16 is kept | accepted 2026-11-17; **changes the scope of Siddharth's check (2): needs his sign-off** |
| P3 | GPU resume claim | resume continues from the latest verified checkpoint (model, optimizer, scheduler, RNG, data order, step); **not bitwise reproducible on GPU** (vLLM repeats differ; CUDA kernels are nondeterministic). Bitwise resume is verified on CPU only | Round 2: seeds are applied (sequences diverge after a median of 28–56 tokens, not at token 0), but the numerics vary with batch composition and scheduling: 2–4 of 128 sequences are identical across processes, and same-engine repeats range from 4 to 122 of 128, with or without prefix caching | accepted 2026-11-17 |
| Scope | Grid | **S-a, the full pre-registered grid.** Re-decide only if the probe shows the measured cost exceeds the budget or the calendar. Pre-specified cut order: S-d (drop Linear) → S-e (Tier 3 offline) → S-b (drop Tier 2, which makes H2 un-supportable) | no grid changes unless forced; cuts in order of least damage to H1/H2 | accepted |

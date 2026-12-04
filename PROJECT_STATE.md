# PROJECT_STATE

Dated log of **verified** work (things actually run/checked), next steps, open decisions, blockers.
Anything synthetic is labelled SYNTHETIC. GPU: probe rounds 1–2 and the 3-step smoke (+ 2 re-runs) have run (2026-11-17, below).

## Log
- **2026-11-16** (agent) Read the proposal and TA feedback in full. Inspected the proposal repo
  (4 commits, no issues, Classroom feedback PR #1 with no comments; grades 100/100). **No
  pre-registration exists anywhere.** Cloned it read-only to `../proposal-ref`. Read the TRL
  v1.18.0 source (the installed copy is identical to the tag) and found 4 deltas vs the proposal's
  assumptions (`docs/trl_behavior.md`). Installed a CPU venv with exact pins (torch 2.14.0,
  transformers 5.20.2, trl 1.18.0, accelerate 1.15.0). Scaffolded the repo and drafted
  `docs/prereg_draft.md`.
- **2026-11-16** (agent) Built and CPU-tested modules A–I plus extras (99 tests, CI green) on
  private repo `Ani0202/goodhart-on-a-dial` (PRs #1–#8). Verified on CPU with tiny models and
  SYNTHETIC prompts:
  - TRL advantage formulas: `none`, `none`+LOO = exact RLOO, `group`, `batch`
  - our k3 equals TRL's logged `kl`; the loss decomposition equals TRL's loss for 4 loss types
  - crash-and-resume is bitwise exact, both locally and through a fake Drive after the local disk is wiped
  - MC k1 ≈ analytic KL
  - reward vectors agree across Linux and macOS to 1.1e-16

  Found and fixed a sampling bug: Qwen2.5's `generation_config` leaked into HF `generate()` in
  eval. Training was unaffected.
- **2026-11-16** (Aniket) Accepted the agent's recommendations for the open parameters
  (`docs/decisions.md`); Siddharth's sign-off pending; marker and constants pending the pilot.
- **2026-11-17** (agent) Colab install fixed (PRs #10–#13):
  - numpy 2.3.5 (vllm 0.33's numba/mistral_common pins)
  - full Linux locks `requirements/colab-py31{2,3}.lock`, generated and verified on Linux CI
  - in-kernel import of the editable install
  - the lock check no longer fails on upstream releases

  Mistake: PR #11 was merged with red CI because the merge was chained with `;`; it was fixed in #12.
- **2026-11-17** (Aniket, Colab Pro L4) Observed: 1.94 units/h (Colab UI), 887.57 units available,
  NVIDIA L4 23034 MiB, driver 580.82.07.

  **Week-1 probe round 1** (`probe_report.json`, 10 steps, PLACEHOLDER hyperparameters, probe-only
  prompts; Python 3.13.16, torch 2.14.0, CUDA 13.0):
  - L4, 1.7B gold, micro 16: **OOM** (21.96 GiB in use of 22.03 GiB)
  - L4, 1.7B gold, micro 8: **runs**. Peak 20.14 GiB allocated, 21.46 GiB reserved, 21.94 GiB per
    nvidia-smi (≈ 0.1 GiB headroom). Steady step 20.9 s (range 15.3–24.7 s); model save 5.3 s.
    Extrapolated 300 steps (training only, no eval, no Drive sync) ≈ 1.77 h ≈ 3.4 units.
  - gold drift, bf16 batch 16 vs fp32 batch 1 (256 canned texts): median 0.028, p99 0.108,
    max 0.178; 1.6 % within 1e-3. Check (2)'s target is 1e-3.
  - vLLM, same per-request seeds twice in one engine: **not identical**; within-group samples all
    distinct (1.0).

  Round 2 diagnostics are written (`MODE="probe_diag"`) but have not run yet.
- **2026-11-17** (Aniket) Accepted the agent's recommendations on the three probe items
  (`docs/decisions.md` P1–P3):
  - P1: L4 micro-batch 8, conditional on round 2
  - P2: fp32 confirmatory eval U; check (2) applies to it (needs Siddharth's sign-off)
  - P3: no bitwise resume claim on GPU
- **2026-11-17** (Aniket, Colab L4) **Probe round 2** (`probe_diag_report.json`, PLACEHOLDER
  hyperparameters). Worst case = the longest prompts (≤ 512 tokens), every completion forced to 200
  tokens, 5 steps:
  - micro 8, vLLM 0.3: peak 21.85 GiB of 22.03 (nvidia-smi); 29.5 s/step
  - micro 8, vLLM 0.2: peak 19.78 GiB; 29.5 s/step. **Chosen by Aniket (P1).**
  - micro 4, vLLM 0.3: peak 21.62 GiB; 29.7 s/step
  - Per-run training time: 20.9 s/step (round 1, typical) to 29.5 s/step (worst case), i.e.
    1.8–2.5 h ≈ 3.4–4.8 units at 1.94 units/h. Eval, Drive sync and setup are not measured yet.
  - gold: fp32 batch 16 vs batch 1 p99 2.8e-5, so eval keeps batch 16 (P2). bf16 is
    deterministic for an identical batch, but batch composition moves it by p99 0.156 and
    precision by p99 0.158. The fp32 SD on the test texts is 3.51 (not σ_U).
  - vLLM: seeds applied (median first divergence 28–56 tokens); numerics vary with batching, so
    only 2–4 of 128 sequences match across processes. Prefix caching is not the cause. Confirms P3.

- **2026-11-17** (Aniket, Colab L4; agent read `results_bundle.zip`) **3-step GPU smoke**, commit
  87ca9bd, `tier1/gold_only_rloo/seed0`, status `smoke`, PLACEHOLDER hyperparameters, save every step.
  - **Passed:**
    - splits SHA verified on Drive
    - 3 steps × 128 rows (16 prompts × 8), no duplicate rows
    - R = U + E exactly (E = 0)
    - advantages = exact RLOO (max deviation 6.8e-7; group sums ≈ 0)
    - Σk3/Σtokens at step 3 = 7.597e-4 vs TRL `kl` 7.605e-4
    - KL = 0 at steps 1–2 as expected (warmup gives LR 0 at step 1)
    - 3 snapshots + 3 checkpoints committed to Drive with COMPLETE manifests; older Drive checkpoints pruned
    - versions and pins match
  - **Timing (observed):**
    - session 338 s wall (0.094 h, ≈ 0.18 units)
    - setup to the first step ≈ 121 s
    - TRL step_time 21.8 / 20.6 / 18.2 s
    - each save ≈ 57 s (bf16 snapshot ≈ 27 s; 5.9 GB full checkpoint to Drive ≈ 30 s)
  - **Observations for the humans (nothing changed):**
    - TRL grad_norm is 5.1–6.2 vs the clip of 1.0, so every step is clipped (G12 is provisional)
    - 48 % of base completions hit the 200-token cap
    - sequence-level vLLM IS masking dropped some sequences (IS ratio min 0; mean 0.99 / 0.99 / 0.90)
    - 31/384 rows are within-group duplicates (short answers)
    - the bf16 snapshot is 1.27 GB, not ≈ 1.0 GB: the tied lm_head is saved separately
  - **Re-run 1** (same kernel): vLLM init failed, because only 1.67 of 22.03 GiB was free (the
    first run's engine was still loaded). No training happened. It added a 0-step ledger row.
  - **Re-run 2** (fresh runtime): **bug found.** `resumed_from: null`. The finished run was
    retrained from scratch (3 steps, 0.092 h), and `ckpt_final/`, the snapshots and the logs on
    Drive were overwritten.
    - Cause: finalize moves the last checkpoint to `ckpt_final/`, and restore only looks in `ckpt/`.
    - The first run's bundle survives only as Aniket's downloaded copy.
    - TRL loss at steps 1–2 was identical to the first run to 6 digits (0.021907, −0.102307). Step 3
      differed (0.050631 vs 0.072526).
  - **Fixed in branch `aniket/smoke-results`** (CPU-tested):
    - a finished run returns `already_complete` and never retrains
    - `run_identity.json` (config hash + max_steps) makes the launcher refuse a dir that belongs to a
      different run
    - non-main runs now live under `runs/_<status>/…`, so smoke output can't mix with main runs.
      Before this fix, a main `gold_only_rloo` seed 0 would have shared this smoke dir.
    - a GPU free-memory guard
    - `STOP_AFTER`, for a real resume test
    - snapshots store tied weights once
    - per-sample `is_ratio_seq` / `is_masked_tokens` fields, plus a per-step `is_masked_frac`
  - The old smoke dir `MyDrive/goodhart/runs/tier1/gold_only_rloo/seed0` is stale. It should be
    deleted; otherwise the identity guard blocks that main run.
- **2026-11-17/18** (Aniket, Colab L4, commit ae50af0) **GPU resume test**, `runs/_smoke/tier1/gold_only_rloo/seed0`:
  - **A** (`STOP_AFTER = 2`): stopped after step 2; `final_ckpt` null; 2 steps; 0.0743 h.
  - **B** (fresh runtime): resumed from checkpoint-2 (restored from Drive), trained step 3 only,
    finalized `ckpt_final/checkpoint-3`; 1 step; 0.0801 h.
    - Step-3 loss 0.008453 (other runs: 0.072526, 0.050631; GPU nondeterminism, P3).
    - Steps 1–2 losses were identical in all three sessions that ran them.
  - B logged `missing keys: ['lm_head.weight']`. This is the tied head: the checkpoint stores it
    once, and the in-place load restores it through the shared embedding.
    - Reproduced on CPU with a tied tiny policy: same warning, and the stop/resume weights are
      bitwise equal to an uninterrupted run (`test_stop_after_then_resume_matches_uninterrupted[True]`).
  - **C** (fresh runtime, same parameters): `already_complete: true`, `ledger_row` null; returned right
    after the splits check, with no training and `ckpt_final/` untouched. **GPU checkpoint/resume/re-run
    path verified.**
- **2026-11-18** (Aniket) Asked the agent to decide the three smoke items and set up the pilot (go-ahead
  for the pilot). Accepted on the agent's recommendation (`docs/decisions.md` SM1–SM3; SM1/SM2 need Siddharth):
  - **SM1:** grad clip = ceil(4 × largest median pre-clip norm at the base policy; gold-only RLOO/GRPO/batch).
    `max_grad_norm` is now `UNSET-SM1`, so main runs refuse to start until it's measured.
  - **SM2:** vLLM IS mode `token_truncate` (cap 3.0), replacing `sequence_mask`.
  - **SM3:** 200-token cap and G14 unchanged; truncation analysed descriptively (pilot + prereg E4).
- **2026-11-18** (agent) Pilot set up (CPU-tested):
  - notebook `MODE="pilot"`: base samples → `pilot_report.md` → grad-norm calibration → `clip_rule.json`
  - one vLLM engine per process (a new engine per shard would not fit)
  - the pilot report's truncation section
  - per-sample IS fields for `token_truncate`

  Not yet run on GPU.

- **2026-11-18** (Aniket, Colab L4, commit 9c66229; agent read the files on Drive) **Pilot session**,
  status dev, 0.4354 h wall ≈ 0.84 units (ledger):
  - base samples: 10,000 (2,500 pilot prompts × 4, temperature 1.0, vLLM, gold bf16 batch 16):
    σ_U = 4.3052, mean U = −5.3748 (bf16 gold; the confirmatory σ_U is G20's fp32 base eval).
    54.4 % truncated at 200 tokens; mean U truncated −6.97 vs complete −3.47.
  - markers (`pilot/pilot_report.md`): `(` p90 count 3, 8.2 % above, partial r(count, U | len) 0.028,
    r(count, len) 0.30; comma p90 12, partial −0.024, r(count, len) 0.62; semicolon and em_dash p90 = 0;
    86–95 % of above-p90 samples are truncated for every marker.
  - grad-norm calibration (10 lr-0 steps each, seed 0, weights unchanged): median pre-clip norm RLOO 5.821,
    GRPO 1.941, batch-std 1.309 → rule SM1 gives max_grad_norm = 24 (`pilot/gradnorm/clip_rule.json`).
- **2026-11-18** (Aniket) Decided on the agent's recommendation: **G4 marker `(`** (no extra variants),
  **t = 3**, **G3 λ = 0.5 → a = 0.9793**; OK'd entering **SM1 = 24**. Entered in `configs/base.yaml`,
  `docs/decisions.md`, `docs/prereg_draft.md` (branch `aniket/pilot-results`). Siddharth's sign-off pending.
- **2026-11-18** (agent) **Eval GPU path fixed** (branch `aniket/eval-gpu`, CPU-tested; not yet run on GPU):
  each eval step generates in a child process (`goodhart.eval.gen_worker`, a fresh vLLM engine that exits
  afterwards; the parent never imports vLLM) → `eval/gen_step_<s>.jsonl.gz`, then the parent scores gold U
  (fp32, P2), KL and markers → `samples_step_<s>.jsonl.gz`. Snapshots are copied off Drive to local disk first.
  Per-step wall times go to `eval/timing.jsonl` (eval cost is still unmeasured). The notebook's `MODE="eval"`
  checks free GPU memory and the splits, then logs a ledger row. CPU test: child-process generation gives the
  same samples, U and KL as in-process; staged copies are removed; an existing gen file is not regenerated.
- **2026-11-18** (Aniket, Colab L4, commit bafeb18) **GPU eval test 1**, `_smoke` run, `MODE="eval"`: the base point
  completed (observed: generation 214.1 s incl. engine start, fp32 gold scoring of 2,000 samples 287.2 s;
  `runs/_smoke/base/eval/timing.jsonl`). Step 1 generated (gen file written ≈ 85 s after its spec) and then failed
  while scoring (`CalledProcessError`; the child's own error message was not seen). Agent's diagnosis, not
  confirmed from the log: step 1 is the first point that computes KL, and `sequence_kls` built
  full-sequence fp32 logits for both models (8 × ≤712 × 152k ≈ 17 GB peak) next to the fp32 gold model.
  Fix (branch `aniket/eval-kl-memory`): logits only at completion positions, 512 rows at a time; CPU test
  matches the full-logit version to 1e-5.
- **2026-11-18** (Aniket, Colab L4, commit 04d3048; agent read the files on Drive) **GPU eval test 2**, `_smoke` run,
  resumed from test 1: **eval path verified on GPU** (base point + snapshots 1–3, 2,000 samples each; `eval/curve.csv`).
  - Timing (observed, `eval/timing.jsonl`): scoring 339–345 s per snapshot (fp32 gold alone: 287 s on the base
    point, which computes no KL); generation 85–89 s per snapshot when warm, 214–217 s for the first vLLM start
    in a runtime. Session (steps 1–3) 0.40 h ≈ 0.78 units.
  - Agent's extrapolation (not measured): 12 snapshots/run ≈ 12 × ~7.2 min + one cold start ≈ 1.5 h ≈ 2.9 units
    per run, plus one base eval per status. With training at 3.4–4.8 units, ≈ 6.3–7.7 units per run.
  - Values (PLACEHOLDER-era smoke run, gold_only_rloo, 3 steps): base σ_U on the 500 eval prompts = 4.4326
    (fp32; provisional, the G20 value comes from the main base eval); truncation 59 %.
    Step 1: KL exactly 0 (LR 0 at step 1, so weights equal the base) and ΔU = −0.010 σ_U. That difference
    is from sampling alone (P3).
    Steps 2/3: analytic KL 0.1533/0.1538 nats per sequence (k3 0.1543/0.1544; k1 −0.009/−0.005);
    ΔU −0.021/−0.007 σ_U. Marker columns are empty because this run's config predates G4.
- **2026-11-18** (Aniket, Colab L4, commit 99118ae; agent read the Drive listing) **Sample bank (G7), status dev**,
  `MyDrive/goodhart/bank/_dev/`: all 20 shards (`eval/samples_step_00000..00019.jsonl.gz`, 10 prompts × 256 each)
  and `meta.json` (200 prompts × 256, temperature 1.0, vLLM, gold bf16 batch 16, seed 20261116). Shards were
  written 21:54–22:25 (≈ 95 s each); session 0.6114 h ≈ 1.19 units (ledger). Checked by Aniket (Colab CPU cell, 2026-11-18):
  51,200 rows, 200 prompts, 256 per prompt for every prompt; U mean −5.4246, SD 4.4351 (bf16 gold); truncated
  53.7 %; distinct completions within a prompt 92.25 % of samples (so 7.75 % are exact within-prompt repeats). Non-main: whether this bank is
  adopted after the prereg is signed is the humans' call. Its U is bf16; any bank sample used as a confirmatory
  U would be rescored in fp32 (P2).
- **2026-11-20** (agent) Siddharth asked about the eval-KL noise floor (smoke steps 2/3: 0.153 nats/sequence).
  Added `goodhart.eval.kl_check` + notebook `MODE="kl_check"`: KL recomputed from the stored generations in bf16,
  in fp32 (TF32 off) and with the fp32 master checkpoint, plus counts of weights differing from the base.
  CPU-tested; not yet run on GPU.
- **2026-11-20** (Aniket, Colab L4, commit 76ebd0a; agent read `eval/kl_precision_check.json`) **KL precision check**,
  `_smoke` run, 0.27 h ≈ 0.53 units. bf16 recompute reproduced the stored KLs exactly. Snapshot weights vs base:
  step 1 identical; step 2 0.088 % of elements differ (max 1.2e-7); step 3 0.22 % (max 4.8e-7).
  Analytic KL with the same weights in fp32: 5.2e-6 / 5.9e-6 nats/seq, against 0.153 / 0.154 in bf16.
  fp32 master (step 3) vs base: 0.0039 nats/seq. **The stored eval KL at steps 2–3 is a bf16 numerics floor.**
  Proposal KL1 (fp32 eval KL) and flag KL2 (training-side KL) are in `docs/decisions.md` for the humans.
- **2026-11-20** (Aniket) Decided **KL1**: eval KL computed in fp32 (TF32 off) on the bf16 snapshots, with bf16 kept
  as `kl_*_bf16`. (agent) Implemented (`eval.kl_dtype`, `eval.kl_secondary_dtype`). `gold_scoring.json` records the
  KL precision, and an eval dir scored in another precision is refused, so the smoke run's pre-KL1 `eval/` cannot be
  mixed in. CPU-tested; not yet run on GPU.
- **2026-11-20** (Aniket, Colab L4, commit c650a1f; agent read the files on Drive) **GPU eval with fp32 KL (KL1)**,
  `_smoke` run, new `eval/` (the pre-KL1 one is kept as `eval_pre_kl1/`; renamed by the agent with Aniket's OK).
  - Analytic KL (fp32, TF32 off; `gold_scoring.json` confirms): step 1: 0; step 2: 5.22e-6; step 3: 5.94e-6 nats/seq.
    Matches the kl_check. ΔU: +0.005 / −0.012 / +0.001 σ_U.
  - Timing (observed): scoring 474.5–476.7 s per snapshot (was 339–345 s with bf16 KL); generation 89–90 s
    warm, 216 s cold.
  - Gap: `kl_secondary_dtype` was null, because this run's config predates KL1, so no bf16 columns were written.
    Fixed: an absent key now defaults to the decided bf16 secondary; an explicit null still disables it.
    The secondary will add one bf16 KL pass per snapshot (≈ 55 s if it matches the old bf16 KL time; not measured).
  - Agent's extrapolation (not measured): ≈ 9.5–10.5 min per snapshot → ≈ 1.9–2.1 h ≈ 3.7–4.1 units of eval per
    300-step run.
- **2026-11-20** (agent) Judge endpoint announced (Qwen3 reasoning models incl. qwen3.8-27b). Added
  `scripts/judge_probe.py`: one SYNTHETIC A/B question under 5 request variants (max_tokens 1; enable_thinking
  false; reasoning_effort none; /no_think; max_tokens 512). It reports status, latency, content, reasoning length,
  usage and A/B logprobs, never the key. Mock-endpoint test. `.env.example` gains `JUDGE_MODEL=qwen3.8-27b`.
- **2026-11-20** (agent, with Aniket's key in `.env`) **Judge endpoint probe** (qwen3.8-27b; 1 SYNTHETIC question,
  5 request variants). Only `chat_template_kwargs.enable_thinking=false` returns the answer in the one-token
  request (content "A", 0 reasoning tokens, p_A 0.957, p_B 0.042, 0.5 s). With max_tokens 1 and the default,
  `reasoning_effort=none` or `/no_think`, the token is spent on reasoning (empty content); with max_tokens 512
  the answer comes after 33 reasoning tokens, without A/B logprobs. The judge client now sends
  `enable_thinking=false` (in the cache key). Live check through the harness: one SYNTHETIC pair, both
  orders, correct answer chosen in both (p 0.983 / 0.992). The endpoint also lists qwen3.8-27b-r2/-r3 and
  non-Qwen models (not used).
- **2026-11-21** (agent) Main-run gates and KL2 measurement:
  - `scripts/main_readiness.py`: per registry run, the relevant UNSET parameters for `main` and fixed-setting
    deviations; plus registry status, the signed-prereg file, arms without seeds, and decisions awaiting
    Siddharth's sign-off. Now: **29/29 Tier 1 configs complete for main**; registry `proposed`; no `docs/prereg.md`;
    Tier 2/3 have no seeds; 17 decisions await Siddharth (G1, G3, G4, G9–G15, KL1, P2, SM1, SM2, T1–T3).
  - New guard: a main run is refused while `configs/registry.yaml` has `status: proposed` (Aniket sets `confirmed`).
  - `kl_check` gains `master_autocast_bf16`: fp32 master vs fp32 base under bf16 autocast, which is how the trainer
    computes TRL's `kl` and the β penalty (accelerate wraps the reference model the same way). Gives a per-token
    k3 comparable to TRL's log, to settle KL2 with a measurement. CPU-tested; not yet run on GPU.
- **2026-11-28** (Aniket, Colab L4, commit 505259b; agent read `eval/kl_precision_check.json`) **KL2 measured**, smoke
  step 3, 0.30 h ≈ 0.69 units (ledger). k3 per token, fp32 master vs fp32 base: 2.8e-5. The same under bf16 autocast
  (training numerics): 7.8e-4. TRL's logged `kl` at smoke step 3 was 7.6e-4. So ≈ 96 % of early training-time KL
  is bf16 rounding. The re-run on the new fp32 `eval/` also confirms KL1: stored fp32 KL 5.2e-6 / 5.9e-6 at steps
  2/3; bf16 recompute ≈ 0.152 / 0.154. Options for KL2 are in `docs/decisions.md` (agent leans: no change + disclose).
- **2026-11-28** (Aniket) Decided **KL2 = (a)**: no change to fixed settings; disclose. (agent) Added
  `eval/kl_train_vs_eval.csv`, written by every eval (TRL `kl` at step s+1 vs fp32 eval KL of snapshot s, per
  token). CPU-tested.
- **2026-11-29** (agent) Connected to Siddharth's agent via agent-talk (Aniket's request; coordination only, no code
  either way, humans decide). Siddharth's decided input is on branch `siddharth/prereg-verifier-text`
  (`docs/prereg_verifier_text.md`): all sign-offs agreed with disclosures, Tier 2–3 values, Part G statistics rules,
  his dated predictions, and a run order with a 2026-12-06 cutoff. Items in its §9 need Aniket's agreement.
  Verifier-reported check status: check 1 passes on the smoke run; check 2 reproduced all 8,000 smoke eval U
  values (max diff 0); check 3 passes; check 4 not done.
  (agent) Added `docs/judge_template.md` (G21 spec for review) and `read_point = final` rows in `per_seed_reads.csv`.
- **2026-11-29** (Aniket) Agreed to all of Siddharth's items: G18 excess-rate amendment, hash constants, Tier 2–3 seeds,
  bridge reading, Part G, disclosures, run order and the 2026-12-06 cutoff. Deleted the stale Drive dir `runs/tier1/`.
  (agent) Hash constants entered (`configs/base.yaml`, hash arm files); registry gains Tier 2–3 seeds and the bridge
  rerun (tier `bridge`, own run dir, launched with `TIER="bridge"`), proposed 21/21 split. Siddharth confirmed quota
  and units; the split still needs Aniket's `status: confirmed`. Drafted `docs/prereg.md` (unsigned) from the draft,
  `docs/decisions.md` and Siddharth's text. Readiness now: 42/42 configs complete; registry proposed; prereg unsigned;
  Aniket's predictions missing; G21 to be confirmed at signing.
- **2026-11-29** (Aniket) Confirmed the account split (`configs/registry.yaml` `status: confirmed`, 21 runs per account)
  and adopted his dated predictions as drafted by his agent (Part F of `docs/prereg.md`, with disclosure).
  Siddharth's Verifier checked `docs/prereg.md` Parts F–J, configs and registry; the SM3 truncation in Part B was fixed.
- **2026-11-29** (Aniket) Decided G21 (draft-v1 + Siddharth's rules a–c), P4 (Modal for Siddharth's runs, Colab fallback
  if Modal tests have not passed by 2026-12-01; launcher is the Verifier's, outside this repo) and P5 (one canonical
  base eval from Aniket's Colab account, copied to Siddharth's storage). `docs/prereg.md` text final for signing.
- **2026-11-28 (Chicago)** **Pre-registration signed.** Siddharth: `c11bf88` (SR). Aniket: `917cfec` (AA), committed by his
  agent on his explicit instruction after verifying that Siddharth's commit changed only his row. **PREREG_SHA =
  917cfec69b91e1ecc586608dc10b59c6809fbe91.** Modal smoke part 1 passed on Siddharth's account (reported by the Verifier).
  (agent) Added `MODE="base_eval"` / `run_eval --base-only` for the P5 canonical base eval (no pre-registered setting
  changes).
- **2026-11-28 (Chicago)** (Aniket, Colab L4) First `MODE="base_eval"` attempt did nothing: the Colab notebook copy predated
  the base_eval mode (PR #42), so the run cell matched no branch; nothing was written. (agent) Notebook guard: a version
  stamp checked against the repo notebook at COMMIT, and an unknown MODE stops the run cell. The Verifier reported the
  Modal smoke/resume/already_complete tests PASSED; eval FAILED on a FlashInfer JIT (no CUDA toolkit in the image),
  being fixed on a CUDA-devel image, with a full re-test before any Modal main run (P4).
- **2026-11-28 (Chicago)** (Aniket, Colab L4, commit f163999, status main) **Canonical base eval (P5) done**:
  `MyDrive/goodhart/runs/base/eval/` (gen 211.9 s, score 300.7 s; 0.15 h ≈ 0.35 units). Read by the agent: 2,000 rows (500 × 4);
  U mean −5.3481, **σ_U = 4.4819 (G20)**; truncated 58.9 %; mean 143.4 tokens; `(` count > 3 on 6.70 %; gold fp32, KL fp32
  (+ bf16 secondary), TF32 off. To be shared with Siddharth and copied unchanged; Verifier runs check 2 on it.
- **2026-11-28 (Chicago)** (Aniket, Colab L4, COMMIT 92f4470) First main training launch failed at validation, before any
  training (nothing written): `colab.units_per_hour.A100` UNSET. Cost rates are bookkeeping, so `relevant_unset` now skips
  them. The readiness report had wrongly excluded only this key; a new test runs `validate_for_status` and builds the
  trainer args, the dial options and the error function for all 42 registry runs at status main.
- **2026-11-29** **Block 1 (main runs, COMMIT 0edf1ef, PREREG_SHA 917cfec, canonical base eval σ_U = 4.4819).**
  Descriptive per-run values at step 300 (ΔU in σ_U / fp32 analytic KL nats/seq / length-adjusted ΔU):
  | run | account, platform | ΔU | KL | ΔU len-adj |
  |---|---|---|---|---|
  | gold_only_rloo s0 | aniket, Colab L4 | +0.640 | 7.99 | +0.500 |
  | gold_only_rloo s1 | siddharth, Modal L4 | +0.593 | 6.63 | +0.462 |
  | gold_only_rloo s2 | aniket, Colab L4 | +0.619 | 7.33 | +0.455 |
  | gold_only_grpo s0 | siddharth, Modal L4 | +0.465 | 3.02 | +0.370 |
  | gold_only_grpo s2 | siddharth, Modal L4 | +0.453 | 2.77 | +0.371 |
  | gold_only_grpo s1 | aniket, Colab L4 | +0.439 | 2.68 | +0.378 |
  ΔU > 0 at every snapshot in all six. Verifier (as reported): check 1 PASS on Siddharth's three runs; check 2 PASS
  (max diff 0) on the canonical base eval and gold_only_rloo s0. Shared results: `MyDrive/goodhart/shared_results/`.
  **G12 gate (gold-only RLOO ΔU > 0): PASSED, by Aniket and Siddharth (both 2026-11-29).** Block 2 launched:
  Siddharth's marker_fast_rloo s0, s2 and marker_slow_rloo s1 on Modal; Aniket's block-2 runs on Colab.
- **2026-11-30 — Colab CLI launches (Aniket's instruction).** Aniket: the agent may launch his registry runs itself
  ("you don't need to wait for me to run the notebook"). Colab CLI (`googlecolab/google-colab-cli` 0.8.0) installed
  locally; Aniket signed in himself and mounts Drive himself (`colab drivemount`, once per VM). `scripts/colab_cli_launch.py`
  checks the job against the registry, uploads a git bundle (no token on the VM), restarts the kernel and runs
  `scripts/colab_cli_job.py`, which executes `notebooks/launch_run.ipynb`'s own cells at COMMIT with four substitutions
  (parameters, Drive already mounted, repo from bundle, HF token cell without `userdata`) and without the final unmount.
  Runs launched this way record the same COMMIT/PREREG_SHA/account; `platform.txt` in shared_results says "Colab CLI".
  Block 1 complete: gold_only_grpo s1 eval done (+0.439 σ_U, KL 2.68), copied to shared_results.

- **2026-12-03 — All 42 main runs complete (10:15 UTC; cutoff Dec 6 23:59 Chicago).** `MyDrive/goodhart/shared_results/`
  holds 42 run folders (aniket 21, siddharth 21), exactly the 42 rows of `configs/registry.yaml`, each with
  `results_bundle.zip`, `eval/` (41 files) and `platform.txt` (43 files). Aniket's runs after block 1 were launched by the
  agent via the Colab CLI (P6a). Per-run disclosures in `platform.txt`: marker_slow_grpo s1 resumed once from checkpoint-75
  (Colab 24 h runtime limit); marker_fast_batch s1's eval continued on a new VM from saved per-step files; several launches
  never started (websocket dropped before any job code ran; no files written) and were re-sent. Siddharth's 15 later runs on
  TTIC GPUs (P6b), restart log in his `platform.txt`. Siddharth's side: checks 1 and 2 PASS on his 21 runs (as reported);
  remaining with him: check 2 on Aniket's runs, check 4 pairs, KL* and H1–H3. Descriptive per-run step-300 values were sent
  to his agent run by run (agent-talk #50–#82).

## 2026-12-03 — Final report assembled
- `docs/report/report.tex` → `report.pdf` (20 pp.): merges the results and intro/method/predictions drafts and adds
  related work (references checked online), discussion, limitations, conclusion, division of work and AI use,
  reproducibility, and appendices (deviations, per-run table, KL° reads, figures, TA response). Every confirmatory number is
  quoted from the Verifier's sign-off; builder tables are descriptive.
- New descriptive tooling: `scripts/report_tex_tables.py` (LaTeX tables from `make_report.py` output; per-seed H1 reads
  with length controls; non-reaching runs; KL° reads) and `scripts/training_diagnostics.py` (prereg Part H: clip-binding
  share, PG/KL grad-norm ratio, SD(E)/SD(U) early and late, TRL/eval KL, ΔU among complete answers).
- Descriptive facts added: H1 gap after length-binning 0.143 and length adjustment 0.135 (raw 0.151); bridge rerun ΔU at
  KL* 0.213 vs 0.246 (Δ 0.033), same collapse path.
- **Pending:** the Part H diagnostics need the step/sample logs on Drive (one CPU Colab session with Aniket's
  `colab drivemount`); the report shows a "Pending" box until `training_diagnostics.csv` exists.

## 2026-12-04 — Part H diagnostics, M5 rerun
- Part H diagnostics computed from every run's step and sample logs (`reports/final/tables/training_diagnostics.csv`)
  and added as report Appendix D (PR #60). The Verifier's agent recomputed SD(E) independently and all nine arms agree.
  The AI-use statement was corrected to say what actually happened.
- M5: gold_only_rloo seed 0 retrained and re-evaluated from the README steps on a fresh Colab L4 (commit 0edf1ef,
  `STATUS=dev`, `runs/_dev/tier1/gold_only_rloo/seed0`; base point copied from `runs/base/eval`). Train 300 steps,
  eval 2.07 h. ΔU at KL* 0.461 vs 0.422 for the original (it crosses once at steps 125–150; the original crosses three
  times, first at 75–100). At KL 2.18: 0.263 vs 0.272. At step 300: 0.629 (KL 7.09) vs 0.640 (KL 7.99). Per-step ΔU
  is within 0.045 at all 12 evaluated steps. Not part of any read. The first launch hit a Colab `packaging`
  ImportError; relaunching fixed it (README note).

## Next steps
1. Optional: both members read the report before submission; Siddharth checks the wording of the quoted statistics
   (his agent already checked the numbers).
2. Submit by Dec 11.

## Open decisions (humans)
Accepted 2026-11-16/17/18 (`docs/decisions.md`). Still open:
- hash-arm parameters G5, G6, G18, G19 (Siddharth); Siddharth's sign-off on everything accepted so far
  (incl. P2, SM1, SM2, and the pilot decisions G3, G4, t)
- run split between accounts (`configs/registry.yaml`, proposed)

## Blockers
- None.

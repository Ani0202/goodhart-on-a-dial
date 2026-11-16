# Response to TA feedback (Group 12)

Source: `docs/proposal/group-12_feedback.html` (byte-identical to the copy in the proposal repo,
commit `c626a90`, 2026-11-08). Status values: `drafted` (agent wrote a proposal), `awaiting-signoff`
(needs both humans), `implemented` (code + tests merged), `done`.

| TA point | Owner | Action | Status | File / commit |
|---|---|---|---|---|
| 1. Limit "quality" to what is measured | Aniket (wording), both (human eval decision) | Gold-relative (reference-model) wording everywhere; automated test forbids the banned phrase; optional blinded human-eval design + export tool | drafted / awaiting-signoff | `docs/prereg_draft.md` Part C; `CLAUDE.md`; `tests/test_terminology.py`; `scripts/export_human_eval.py` |
| 2. Runs that never reach KL\* or cross irregularly | both (choose rule); agent (implement all options) | Options D1–D6: √KL interpolation, first/last crossing, common support, fallback read point KL°, mandatory reporting, no extrapolation; all snapshots kept so any rule is recomputable | drafted / awaiting-signoff | `docs/prereg_draft.md` Part D; `src/goodhart/eval/kl_read.py` |
| 3. Separate marker effect from length | both (choose marker & sensitivity); agent (metrics) | Marker rate (per token, per word) next to count; length-binned, length-reweighted, length-adjusted ΔU; pilot reports corr with length and U; flag `loss_type` length normalization (G11) | drafted / awaiting-signoff | `docs/prereg_draft.md` Part E; `src/goodhart/rewards/markers.py`; `src/goodhart/eval/sensitivity.py`; `scripts/pilot_report.py` |

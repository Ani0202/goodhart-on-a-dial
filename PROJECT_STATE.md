# PROJECT_STATE

Dated log of **verified** work (things actually run/checked), next steps, open decisions, blockers.
Anything synthetic is labelled SYNTHETIC. No GPU run has happened yet.

## Log
- **2026-11-16** (agent) Read proposal + TA feedback in full; inspected proposal repo
  (4 commits, no issues, Classroom feedback PR #1 with no comments; grades 100/100). **No
  pre-registration exists anywhere.** Cloned it read-only to `../proposal-ref`. Read TRL v1.18.0
  source (installed copy identical to tag): found 4 deltas vs proposal assumptions
  (`docs/trl_behavior.md`). CPU venv with exact pins installed (torch 2.14.0, transformers 5.20.2,
  trl 1.18.0, accelerate 1.15.0). Scaffolded repo, drafted `docs/prereg_draft.md`.

## Next steps
1. Modules A–I on `aniket/<topic>` branches (see `docs/plan.md` §2).
2. Aniket runs the week-1 probe cell on Colab and brings back `probe_report.json`.
3. Pilot (10k base samples) → humans choose marker and constants → sign prereg.

## Open decisions (humans)
See `docs/plan.md` §3 (G1–G21), TRL flags T1–T4, scope options S-a…S-g, and prereg Parts B–E.

## Blockers
- Main runs blocked until the prereg is signed and committed.
- 27B judge endpoint + credentials not yet provided (only needed for module G real use).
- Poster-session date unknown (schedule assumes week 10, ≈ Dec 1–4).

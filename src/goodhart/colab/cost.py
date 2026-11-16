"""Colab compute-unit ledger vs the proposal budget.

Each finished (or interrupted) session appends one row to ``costs/ledger.csv`` (small, committed):
run_id, account, session_start, session_end, wall_hours, gpu, steps_done (committed
to a verified checkpoint this session), units_est (wall_hours x
the configured units/hour), units_actual (typed in from the Colab UI, may be blank), note.

    python -m goodhart.colab.cost summary costs/ledger.csv
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = ["run_id", "account", "session_start", "session_end", "wall_hours", "gpu", "steps_done",
           "units_est", "units_actual", "note"]

#: Proposal §4 budget table (Colab units).
BUDGET = {"pilot_bank": 45, "tier1": 495, "tier2_tier3": 220, "final_eval_contingency": 235,
          "planned_total": 990, "reserve": 510, "combined": 1500, "per_run": 17}


def append(ledger: str | Path, row: dict) -> None:
    p = Path(ledger)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLUMNS})


def units_estimate(wall_hours: float, gpu: str, units_per_hour: dict) -> float | None:
    rate = units_per_hour.get(gpu)
    return None if rate in (None, "UNSET") else round(float(wall_hours) * float(rate), 2)


def summarize(ledger: str | Path) -> dict:
    rows = []
    if Path(ledger).exists():
        with open(ledger, newline="") as f:
            rows = list(csv.DictReader(f))

    def units(r):
        return float(r["units_actual"]) if r["units_actual"] not in ("", None) else float(r["units_est"] or 0)

    per_run = defaultdict(float)
    per_account = defaultdict(float)
    for r in rows:
        per_run[r["run_id"]] += units(r)
        per_account[r["account"]] += units(r)
    total = sum(per_run.values())
    tier = defaultdict(float)
    for rid, u in per_run.items():
        tier[rid.split("/")[0]] += u
    return {"total_units": round(total, 2), "per_account": dict(per_account), "per_tier": dict(tier),
            "per_run": dict(per_run), "n_runs": len(per_run),
            "mean_units_per_run": round(total / len(per_run), 2) if per_run else None,
            "budget": BUDGET, "remaining_vs_combined": round(BUDGET["combined"] - total, 2)}


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "summary":
        import json

        print(json.dumps(summarize(sys.argv[2]), indent=2))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

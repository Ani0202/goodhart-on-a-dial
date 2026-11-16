"""Write the pilot report from base-sample shards (CPU).

    python scripts/pilot_report.py --samples DRIVE/pilot --out reports/pilot_report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from goodhart.basesamples import iter_rows
from goodhart.pilot import write_report

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true", help="label the report SYNTHETIC")
    a = ap.parse_args()
    rows = list(iter_rows(a.samples))
    meta = Path(a.samples) / "meta.json"
    synthetic = a.synthetic or (meta.exists() and json.loads(meta.read_text()).get("synthetic", False))
    rep = write_report(rows, a.out, synthetic=synthetic, source=a.samples)
    print(f"wrote {a.out} ({rep['n_samples']} samples)")

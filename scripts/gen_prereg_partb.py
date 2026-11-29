"""Regenerate Part B of docs/prereg.md from docs/decisions.md (the single source of every chosen value).

    python scripts/gen_prereg_partb.py          # rewrites the Part B table in place

Rows are the decisions.md table rows whose first cell is an ID (G1..., t, T1..., P1..., SM1..., KL1..., Part C/D/E);
columns: ID, item, value, status (the last cell). Escaped pipes (\\|) stay inside a cell.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HEADER = "| ID | Parameter | Value | Decided |"


def cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def part_b_table(decisions: str) -> str:
    rows = []
    for line in decisions.splitlines():
        if not re.match(r"\|\s*([A-Z]{1,2}\d{1,2}|t|Part [CDE])\s*\|", line):
            continue
        c = cells(line)
        if len(c) >= 4:
            rows.append(f"| {c[0]} | {c[1]} | {c[2]} | {c[-1]} |")
    return "\n".join([HEADER, "|---|---|---|---|", *rows])


def main() -> None:
    prereg = REPO / "docs" / "prereg.md"
    s = prereg.read_text()
    i = s.index(HEADER)
    j = s.index("\n\n", i)
    prereg.write_text(s[:i] + part_b_table((REPO / "docs" / "decisions.md").read_text()) + s[j:])


if __name__ == "__main__":
    main()

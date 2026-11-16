"""Regenerate the field tables in docs/log_schema.md from goodhart.runlog.schema (use --check in CI)."""

from __future__ import annotations

import sys
from pathlib import Path

from goodhart.runlog.schema import schema_markdown

DOC = Path(__file__).resolve().parents[1] / "docs" / "log_schema.md"
BEGIN, END = "<!-- BEGIN GENERATED TABLES -->", "<!-- END GENERATED TABLES -->"


def render(text: str) -> str:
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    return f"{head}{BEGIN}\n{schema_markdown()}{END}{tail}"


if __name__ == "__main__":
    cur = DOC.read_text()
    new = render(cur)
    if "--check" in sys.argv:
        sys.exit(0 if cur == new else 1)
    DOC.write_text(new)
    print("updated", DOC)

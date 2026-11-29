"""What still blocks main runs? (read-only; CPU; no credentials)

    python scripts/main_readiness.py            # markdown report to stdout

Per registry run: relevant UNSET parameters for status ``main`` (with the launcher-supplied splits path and
an A100-only cost rate excluded), and fixed-setting deviations. Global gates: registry status, signed
pre-registration file, Tier 2/3 seeds, decisions still awaiting Siddharth's sign-off.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from goodhart.colab.bootstrap import REPO, resolve_run_config
from goodhart.colab.registry import load_registry, registry_status
from goodhart.config import check_fixed_settings, relevant_unset

LAUNCHER_SET = {"data.splits_file"}          # the notebook passes the Drive splits path
GPU_DEPENDENT = {"colab.units_per_hour.A100"}  # only needed when running on an A100


def prereg_signed(path: Path) -> bool:
    """True only if the file exists and both rows of its "## Sign-off" table carry initials and a date."""
    if not path.exists():
        return False
    text = path.read_text()
    if "## Sign-off" not in text:
        return False
    rows = [line for line in text.split("## Sign-off", 1)[1].splitlines() if line.startswith("| ")
            and ("Aniket" in line or "Siddharth" in line)]
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    return len(cells) >= 2 and all(len(c) >= 3 and c[1] and c[2] for c in cells)


def run_report(repo: Path = REPO) -> dict:
    reg_path = repo / "configs" / "registry.yaml"
    rows = []
    for a in load_registry(reg_path):
        cfg = resolve_run_config(a.arm, a.seed, status="main", prereg_sha="PENDING",
                                 tier=a.tier if a.tier == "bridge" else None)
        unset = [k for k in relevant_unset(cfg) if k not in LAUNCHER_SET | GPU_DEPENDENT]
        rows.append({"run_id": a.run_id, "account": a.account, "unset": unset, "fixed_deviations": check_fixed_settings(cfg)})
    import yaml

    reg = yaml.safe_load(reg_path.read_text())
    empty_tiers = sorted({r["tier"] + "/" + r["arm"] for r in reg["runs"] if not r["seeds"]})
    pat = re.compile(r"sign-off pending|needs (his|Siddharth's) sign-off|Siddharth to sign", re.I)
    pending: set[str] = set()
    for line in (repo / "docs" / "decisions.md").read_text().splitlines():  # table rows: first cell is the ID
        m = re.match(r"\|\s*([A-Z]{1,2}\d{1,2})\s*\|", line)
        if m and pat.search(line):
            pending.add(m.group(1))
    for line in (repo / "configs" / "base.yaml").read_text().splitlines():  # "# <ID> ACCEPTED ...; ... pending"
        m = re.search(r"#\s*([A-Z]{1,2}\d{1,2})\b", line)
        if m and pat.search(line):
            pending.add(m.group(1))
    pending_ids = sorted(pending, key=lambda x: (re.sub(r"\d", "", x), int(re.sub(r"\D", "", x))))
    return {"registry_status": registry_status(reg_path), "prereg_signed_file": prereg_signed(repo / "docs" / "prereg.md"),
            "runs": rows, "arms_without_seeds": empty_tiers, "decisions_pending_siddharth": pending_ids}


def to_markdown(rep: dict) -> str:
    ok = [r for r in rep["runs"] if not r["unset"] and not r["fixed_deviations"]]
    out = ["# Main-run readiness", "",
           f"- registry status: **{rep['registry_status']}** (main runs need `confirmed`)",
           f"- `docs/prereg.md` signed by both members: **{'yes' if rep['prereg_signed_file'] else 'no'}**",
           f"- registry runs whose config is complete for `main`: **{len(ok)} / {len(rep['runs'])}**",
           f"- arms with no seeds assigned yet: {', '.join(rep['arms_without_seeds']) or 'none'}",
           f"- decisions awaiting Siddharth's sign-off (decisions.md, base.yaml): {', '.join(rep['decisions_pending_siddharth']) or 'none'}",
           ""]
    bad = [r for r in rep["runs"] if r not in ok]
    if bad:
        out += ["| run | account | UNSET | fixed-setting deviations |", "|---|---|---|---|"]
        out += [f"| {r['run_id']} | {r['account']} | {', '.join(r['unset']) or '-'} | {'; '.join(r['fixed_deviations']) or '-'} |"
                for r in bad]
    return "\n".join(out) + "\n"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(to_markdown(run_report()))


if __name__ == "__main__":
    main()

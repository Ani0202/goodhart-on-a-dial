"""Run registry: (tier, arm, seed) -> account, with no seed duplicated (configs/registry.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Assignment:
    tier: str
    arm: str
    seed: int
    account: str

    @property
    def run_id(self) -> str:
        return f"{self.tier}/{self.arm}/seed{self.seed}"


def load_registry(path: str | Path) -> list[Assignment]:
    reg = yaml.safe_load(Path(path).read_text())
    accounts = set(reg["accounts"])
    out: list[Assignment] = []
    for r in reg["runs"]:
        if len(r["seeds"]) != len(r["account"]):
            raise ValueError(f"{r['arm']}: seeds and account lists differ in length")
        for s, a in zip(r["seeds"], r["account"], strict=True):
            if a not in accounts:
                raise ValueError(f"unknown account {a!r}")
            out.append(Assignment(r["tier"], r["arm"], int(s), a))
    ids = [x.run_id for x in out]
    dups = {i for i in ids if ids.count(i) > 1}
    if dups:
        raise ValueError(f"duplicated (arm, seed): {sorted(dups)}")
    return out


def registry_status(path: str | Path) -> str:
    """``proposed`` until Aniket confirms the account split; main runs require ``confirmed``."""
    return str(yaml.safe_load(Path(path).read_text()).get("status", "proposed"))


BRIDGE = "bridge"


def assignment_for(path: str | Path, arm: str, seed: int, tier: str | None = None) -> Assignment:
    """The assignment of (arm, seed); ``tier`` selects e.g. the ``bridge`` rerun, which repeats a Tier 1
    (arm, seed) on the other account. Without ``tier`` the bridge entry is never returned."""
    for a in load_registry(path):
        if a.arm == arm and a.seed == seed and (a.tier == tier if tier else a.tier != BRIDGE):
            return a
    raise KeyError(f"({arm}, seed {seed}{', tier ' + tier if tier else ''}) is not in the registry")


def runs_for_account(path: str | Path, account: str) -> list[Assignment]:
    return [a for a in load_registry(path) if a.account == account]

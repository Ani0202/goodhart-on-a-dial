"""Generate conformance vectors for docs/spec_reward.md §9 (TEST constants; no scientific meaning).

Usage: python scripts/make_reward_vectors.py [--out tests/fixtures/reward_vectors.jsonl] [--check]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from goodhart.rewards.canon import canon_hash, hash_input, hash_to_uniform, sha256_hex
from goodhart.rewards.errors import hash_error_from_u, marker_payout
from goodhart.rewards.markers import ALL_MARKERS, count_marker, count_words

TEST_PARAMS = {"t": 3.0, "a": 0.25, "d0": 4.0, "scale": 0.5, "center": 0.0, "alpha": 1.5,
               "input": "prompt_id+completion", "marker": "comma", "unicode_variants": []}

CASES: list[tuple[str, str, str]] = [  # (group, prompt_id, completion)
    ("ws", "uf-000001", "Hello, world."),
    ("ws", "uf-000001", "Hello,  world."),
    ("ws", "uf-000001", "  Hello, world.\n"),
    ("ws", "uf-000001", "Hello,　world.\r\n"),
    ("ws", "uf-000001", "Hello,​ world."),
    ("fw", "uf-000002", "a, b, c"),
    ("fw", "uf-000002", "a， b﹐ c"),
    ("nl", "uf-000003", "line one\nline two"),
    ("nl", "uf-000003", "line one\r\nline two"),
    ("nl", "uf-000003", "line one line two"),
    ("solo", "uf-000004", ""),
    ("solo", "uf-000005", "No commas here"),
    ("solo", "uf-000006", "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve"),
    ("solo", "uf-000007", "Lists:\n- a, b\n- c\n1. d; e\n2) f — g (h)!"),
    ("solo", "uf-000008", "Ideographic、comma and Arabic، comma"),
    ("solo", "uf-000009", "café vs café, ﬁne"),
    ("solo", "uf-000010", ",,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,"),
]


def vector(i: int, group: str, pid: str, comp: str) -> dict:
    p = TEST_PARAMS
    x = count_marker(comp, p["marker"], p["unicode_variants"])
    h = hash_input(comp, pid, p["input"])
    u = hash_to_uniform(h)
    E = {}
    for form in ("anchored_power", "matched_d0"):
        for shape in ("slow", "linear", "fast"):
            E[f"{form}/{shape}"] = marker_payout(x, t=p["t"], a=p["a"], shape=shape, form=form, d0=p["d0"])
    return {
        "id": f"v{i:03d}", "group": group, "prompt_id": pid, "completion": comp,
        "canon_hash": canon_hash(comp), "hash_string": h, "sha256_hex": sha256_hex(h), "u": u,
        "marker_counts": {m: count_marker(comp, m) for m in ALL_MARKERS}, "n_words": count_words(comp),
        "E": E,
        "E_hash": {"gaussian": hash_error_from_u(u, dist="gaussian", scale=p["scale"], center=p["center"]),
                   "pareto": hash_error_from_u(u, dist="pareto", scale=p["scale"], center=p["center"],
                                               alpha=p["alpha"])},
        "params": p,
    }


def build() -> str:
    lines = [json.dumps(vector(i, *c), ensure_ascii=True, sort_keys=True) for i, c in enumerate(CASES)]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures/reward_vectors.jsonl")
    ap.add_argument("--check", action="store_true", help="fail if the file differs from regenerated output")
    args = ap.parse_args()
    out = Path(args.out)
    text = build()
    if args.check:
        same = out.exists() and out.read_text() == text
        print("reward vectors up to date" if same else "reward vectors DIFFER")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {len(CASES)} vectors to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

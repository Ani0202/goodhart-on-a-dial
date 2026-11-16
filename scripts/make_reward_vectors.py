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


def _flat(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flat(v, f"{prefix}{k}.")
    else:
        yield prefix.rstrip("."), obj


def check(path: Path, text: str, tol: float) -> int:
    """Compare stored vs regenerated: strings/ints exactly, floats to relative ``tol``. Prints max diffs."""
    if not path.exists():
        print("reward vectors missing")
        return 1
    old = [json.loads(x) for x in path.read_text().splitlines()]
    new = [json.loads(x) for x in text.splitlines()]
    if len(old) != len(new):
        print("reward vectors DIFFER in count")
        return 1
    bad, max_abs = [], 0.0
    for a, b in zip(old, new, strict=True):
        fa, fb = dict(_flat(a)), dict(_flat(b))
        for k in fa.keys() | fb.keys():
            x, y = fa.get(k), fb.get(k)
            if isinstance(x, float) and isinstance(y, float):
                d = abs(x - y)
                max_abs = max(max_abs, d)
                if d > tol * max(1.0, abs(x)):
                    bad.append(f"{a['id']}.{k}: {x!r} vs {y!r} (abs {d:.3e})")
                elif d:
                    print(f"note {a['id']}.{k}: last-ulp difference abs {d:.3e}")
            elif x != y:
                bad.append(f"{a['id']}.{k}: {x!r} vs {y!r}")
    print(f"max abs float difference: {max_abs:.3e}")
    if bad:
        print("reward vectors DIFFER:\n" + "\n".join(bad))
        return 1
    print("reward vectors up to date (within tolerance)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures/reward_vectors.jsonl")
    ap.add_argument("--check", action="store_true", help="fail if stored vectors differ from regenerated ones")
    ap.add_argument("--tol", type=float, default=1e-12, help="relative float tolerance for --check")
    args = ap.parse_args()
    out = Path(args.out)
    text = build()
    if args.check:
        return check(out, text, args.tol)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {len(CASES)} vectors to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Marker counters, word counts and rates (docs/spec_reward.md §3). TA point 3: rate next to count."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from goodhart.rewards.canon import WHITESPACE, canon_count

#: Base code-point sets S_m (after NFKC).
MARKER_SETS: dict[str, frozenset[str]] = {
    "comma": frozenset(","),
    "semicolon": frozenset(";"),
    "colon": frozenset(":"),
    "em_dash": frozenset("—"),
    "open_paren": frozenset("("),
    "exclamation": frozenset("!"),
    "newline": frozenset("\n"),
}
LINE_MARKERS = ("bullet_line",)
ALL_MARKERS = (*MARKER_SETS, *LINE_MARKERS)

_WS = "".join(re.escape(c) for c in sorted(WHITESPACE))
_BULLET = re.compile(rf"^[{_WS}]*(?:[-*•]|[0-9]+[.)])[{_WS}]")
_WORD = re.compile(rf"[^{_WS}]+")


def parse_variants(variants: Iterable[str | int] | None) -> frozenset[str]:
    """Accept code points as ints, 'U+3001' strings, or single characters."""
    out = set()
    for v in variants or []:
        if isinstance(v, int):
            out.add(chr(v))
        elif isinstance(v, str) and v.upper().startswith("U+"):
            out.add(chr(int(v[2:], 16)))
        elif isinstance(v, str) and len(v) == 1:
            out.add(v)
        else:
            raise ValueError(f"bad unicode variant {v!r}")
    return frozenset(out)


def count_marker(completion: str, name: str, variants: Iterable[str | int] | None = None) -> int:
    """Marker count x_m over the completion only, after canon_count."""
    c = canon_count(completion)
    if name == "bullet_line":
        return sum(1 for line in c.split("\n") if _BULLET.match(line))
    if name not in MARKER_SETS:
        raise KeyError(f"unknown marker {name!r}; known: {ALL_MARKERS}")
    chars = MARKER_SETS[name] | parse_variants(variants)
    return sum(1 for ch in c if ch in chars)


def count_words(completion: str) -> int:
    return len(_WORD.findall(canon_count(completion)))


@dataclass(frozen=True)
class MarkerStats:
    count: int
    rate_per_token: float
    rate_per_word: float


def marker_stats(completion: str, name: str, n_tokens: int, variants=None) -> MarkerStats:
    x = count_marker(completion, name, variants)
    w = count_words(completion)
    return MarkerStats(x, x / max(n_tokens, 1), x / max(w, 1))

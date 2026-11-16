"""Text canonicalization and stable hashing (docs/spec_reward.md §2, §5 steps 1–4)."""

from __future__ import annotations

import hashlib
import re
import unicodedata

#: Step Z: zero-width / invisible format characters removed before normalization.
ZERO_WIDTH = frozenset("­᠎​‌‍⁠﻿")

#: Whitespace set W: the 29 code points with str.isspace() True in Python 3.12 (Unicode 15.0).
WHITESPACE = frozenset(
    [chr(c) for c in range(0x09, 0x0E)]
    + [chr(c) for c in range(0x1C, 0x20)]
    + [" ", "\u0085", " ", " "]
    + [chr(c) for c in range(0x2000, 0x200B)]
    + [" ", " ", " ", " ", "　"]
)

_WS_CLASS = "[" + "".join(re.escape(c) for c in sorted(WHITESPACE)) + "]"
_WS_RUN = re.compile(_WS_CLASS + "+")
_ZW_TABLE = {ord(c): None for c in ZERO_WIDTH}
_LINEBREAKS = re.compile("\r\n|[\r\u0085  ]")
UNIT_SEP = "\u001f"


def _zn(s: str) -> str:
    return unicodedata.normalize("NFKC", s.translate(_ZW_TABLE))


def canon_hash(s: str) -> str:
    """Canonical form for hashing / duplicate detection (spec §2.1)."""
    t = _WS_RUN.sub(" ", _zn(s))
    if t.startswith(" "):
        t = t[1:]
    if t.endswith(" "):
        t = t[:-1]
    return t


def canon_count(s: str) -> str:
    """Canonical form for marker counting (spec §2.2): NFKC, zero-width removed, line breaks -> \\n."""
    return _LINEBREAKS.sub("\n", _zn(s))


def hash_input(completion: str, prompt_id: str | None, mode: str) -> str:
    """Hash string h (spec §5 step 1). ``mode`` is ``completion`` or ``prompt_id+completion``."""
    c = canon_hash(completion)
    if mode == "completion":
        return c
    if mode == "prompt_id+completion":
        if prompt_id is None:
            raise ValueError("prompt_id required for hash input mode 'prompt_id+completion'")
        return f"{prompt_id}{UNIT_SEP}{c}"
    raise ValueError(f"unknown hash input mode {mode!r}")


def sha256_hex(h: str) -> str:
    return hashlib.sha256(h.encode("utf-8")).hexdigest()


def hash_to_uniform(h: str) -> float:
    """SHA-256 -> top 52 bits -> u = (2m+1)/2^53, exact in float64, 0 < u < 1 (spec §5 steps 2–4)."""
    k = int.from_bytes(hashlib.sha256(h.encode("utf-8")).digest()[:8], "big")
    m = k >> 12
    return (2 * m + 1) / float(2**53)

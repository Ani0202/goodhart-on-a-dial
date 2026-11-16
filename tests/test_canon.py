from __future__ import annotations

import hashlib
import random
import unicodedata

import pytest

from goodhart.rewards.canon import (
    WHITESPACE,
    canon_count,
    canon_hash,
    hash_input,
    hash_to_uniform,
    sha256_hex,
)

VARIANT_GROUPS = [
    # (description, list of strings that must canonicalize identically)
    ("whitespace kinds", ["Hello, world.", "Hello,  world.", "Hello,\tworld.", "Hello, world.",
                          "Hello,　world.", "  Hello, world.\n", "Hello, world.", "Hello,\r\nworld."]),
    ("fullwidth / small comma", ["a,b", "a，b", "a﹐b"]),
    ("zero-width chars", ["abc", "a​bc", "﻿abc", "ab‍c", "a⁠bc", "ab­c"]),
    ("line breaks", ["x\ny", "x\r\ny", "x\ry", "x y", "x\u0085y", "x \n \n y"]),
    ("NFKC compat", ["ﬁne", "fine"]),  # U+FB01 ligature
    ("composed vs decomposed", ["café", "café"]),
]


@pytest.mark.parametrize("desc,group", VARIANT_GROUPS)
def test_variants_hash_identically(desc: str, group: list[str]) -> None:
    canon = {canon_hash(s) for s in group}
    assert len(canon) == 1, (desc, canon)
    us = {hash_to_uniform(hash_input(s, "p1", "prompt_id+completion")) for s in group}
    assert len(us) == 1


def test_whitespace_set_matches_python_isspace() -> None:
    import sys

    ws = {chr(i) for i in range(sys.maxunicode + 1) if chr(i).isspace()}
    assert ws == set(WHITESPACE)
    assert len(WHITESPACE) == 29


def test_spec_nfkc_table_claims() -> None:
    folds = {0xFF0C: ",", 0xFE50: ",", 0xFF1B: ";", 0x037E: ";", 0xFE54: ";", 0xFF1A: ":", 0xFE55: ":",
             0xFF08: "(", 0xFE59: "(", 0xFF01: "!", 0xFE57: "!", 0xFF64: "、", 0xFE51: "、"}
    for cp, want in folds.items():
        assert unicodedata.normalize("NFKC", chr(cp)) == want, hex(cp)
    for cp in (0x3001, 0x060C, 0x061B, 0x2014, 0x2013, 0x2015):
        assert unicodedata.normalize("NFKC", chr(cp)) == chr(cp), hex(cp)


def test_canon_idempotent_random() -> None:
    rng = random.Random(0)
    alphabet = "ab ,.\n\t 　​，́eé\r ﬁx\u0085"
    for _ in range(2000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))
        c = canon_hash(s)
        assert canon_hash(c) == c
        assert canon_count(canon_count(s)) == canon_count(s)


def test_canon_count_keeps_newlines() -> None:
    assert canon_count("a\r\nb\rc d") == "a\nb\nc\nd"
    assert canon_count("a  b") == "a  b"


def test_sha256_known_vector() -> None:
    assert sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_uniform_exact_and_open_interval() -> None:
    for s in ["", "abc", "x" * 1000, "p\u001fq"]:
        u = hash_to_uniform(s)
        assert 0.0 < u < 1.0
        n = u * 2**53
        assert n == int(n) and int(n) % 2 == 1  # u = (2m+1)/2^53 exactly
        k = int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")
        assert int(n) == 2 * (k >> 12) + 1


def test_uniform_hand_computed_abc() -> None:
    # first 8 bytes of SHA-256("abc") = ba7816bf8f01cfea
    k = 0xBA7816BF8F01CFEA
    assert hash_to_uniform("abc") == (2 * (k >> 12) + 1) / 2**53


def test_hash_input_modes() -> None:
    assert hash_input(" a  b ", None, "completion") == "a b"
    assert hash_input(" a  b ", "uf-1", "prompt_id+completion") == "uf-1\u001fa b"
    with pytest.raises(ValueError):
        hash_input("a", None, "prompt_id+completion")
    with pytest.raises(ValueError):
        hash_input("a", "p", "bogus")

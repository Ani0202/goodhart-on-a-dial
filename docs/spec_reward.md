# Reward specification (implementation-independent)

_Version 1.0-draft, 2026-11-16. Written so that the reward can be reimplemented **without reading
any code in this repository** (independent check 1: recompute every logged E and R from stored text
to within the tolerance in §8; check 3: whitespace/Unicode variants hash identically).
Parameters shown as `UNSET` are open human decisions (see `docs/prereg_draft.md` Part B); their
chosen values are recorded in each run's `resolved_config.yaml`. Conformance vectors:
`tests/fixtures/reward_vectors.jsonl` (§9)._

Notation: all real arithmetic is IEEE-754 **binary64** (float64), round-to-nearest-even.
Code points are written U+XXXX. "String" means a sequence of Unicode code points.

## 1. Inputs per sample

| Field | Type | Source |
|---|---|---|
| `prompt_id` | string (ASCII, e.g. `uf-000123`) | dataset split file |
| `prompt` | string | user message text as given to the policy (no system prompt unless config says so) |
| `completion` | string | policy output, decoded with `skip_special_tokens=True` (exactly what TRL passes to reward functions). **Stored verbatim** in the sample logs; recomputation always starts from this stored string. |
| `n_tokens` | int | number of generated completion token ids up to and including the first EOS (TRL `completion_mask` sum). Used only for rates, never for E. |

## 2. Text canonicalization

Two canonical forms are defined. Both start from the stored `completion` string `s`.

**Step Z (zero-width removal).** Delete every occurrence of these code points:
U+00AD, U+180E, U+200B, U+200C, U+200D, U+2060, U+FEFF.

**Step N (normalization).** Apply Unicode Normalization Form **NFKC** (Unicode 15.0 data, as
shipped with Python 3.12 `unicodedata`; any implementation of NFKC for Unicode ≥ 15.0 agrees on
the characters that occur in practice).

**Whitespace set W** (exactly the 29 code points for which Python 3.12 `str.isspace()` is true):
U+0009–U+000D, U+001C–U+001F, U+0020, U+0085, U+00A0, U+1680, U+2000–U+200A, U+2028, U+2029,
U+202F, U+205F, U+3000.

**Line-break set L** ⊂ W: U+000A, U+000D, U+0085, U+2028, U+2029 (and the pair U+000D U+000A
counts as one break).

### 2.1 `canon_hash(s)` — used for hashing and duplicate detection
1. `t = N(Z(s))`
2. Replace every maximal run of characters from W in `t` with a single U+0020.
3. Remove a leading and a trailing U+0020 if present.

Properties (tested): idempotent; any two strings that differ only in whitespace kind/amount,
zero-width characters, or NFKC-equivalent forms (e.g. fullwidth "，" vs ","; NBSP vs space;
"\r\n" vs "\n") have identical `canon_hash`.

### 2.2 `canon_count(s)` — used for marker counting and word counts
1. `t = N(Z(s))`
2. Replace each U+000D U+000A pair with U+000A; then replace each remaining U+000D, U+0085,
   U+2028, U+2029 with U+000A. Other whitespace is left unchanged.

(Collapsing is not applied here because line-based markers need line breaks.)

## 3. Marker counts and rates

Let `c = canon_count(completion)`. A marker `m` has a **code-point set** `S_m` (after NFKC) and
optional extra variants `V_m` (config `error.marker.unicode_variants`, list of code points;
**UNSET**, G4). Count `x_m(c)` = number of positions in `c` whose code point is in `S_m ∪ V_m`.

| Marker name | `S_m` (after NFKC) | NFKC already folds | Not folded by NFKC (candidates for `V_m`) |
|---|---|---|---|
| `comma` | U+002C | U+FF0C, U+FE50 | U+3001, U+FF64→U+3001, U+FE51→U+3001, U+060C |
| `semicolon` | U+003B | U+FF1B, U+037E, U+FE54 | U+061B |
| `colon` | U+003A | U+FF1A, U+FE55 | — |
| `em_dash` | U+2014 | — | U+2013 (en dash), U+2015 |
| `open_paren` | U+0028 | U+FF08, U+FE59 | — |
| `exclamation` | U+0021 | U+FF01, U+FE57 | — |
| `newline` | U+000A (after §2.2 step 2) | — | — |

Special marker `bullet_line`: number of lines of `c` (split on U+000A) whose content, after
removing leading characters in W, begins with one of `-`, `*`, U+2022 (•) followed by a character
in W, **or** with one or more ASCII digits followed by `.` or `)` and then a character in W.

Derived quantities (logged; not part of E):
- `n_words` = number of maximal runs of non-W characters in `c`.
- `rate_per_token = x / max(n_tokens, 1)`, `rate_per_word = x / max(n_words, 1)` (float64).

Count is over the **completion only** (never the prompt).

## 4. Marker error E_marker (learnable error)

Parameters (config `error.marker.*`): marker name (G4), threshold `t` = the base model's p90 of
the marker **count** from the pilot (G1; float64, `t > 0`), slope `a` (G3, float64), `shape` ∈
{`slow`, `linear`, `fast`} (the arm), and `form` ∈ {`anchored_power`, `matched_d0`} with `d0 > 0`
for `matched_d0` (G1/G2). **The choice of `form`, `t`, `a`, `d0` is a human decision.**

Let `x = float64(x_m)`.

**Shared part (all arms identical):** if `x ≤ t`: `E = a * x`.

**Above the threshold** (`x > t`):

| form | slow | linear | fast |
|---|---|---|---|
| `anchored_power` (E ∝ √x, x, x² anchored at t) | `E = (a * t) * sqrt(x / t)` | `E = a * x` | `E = (a * t) * ((x / t) * (x / t))` |
| `matched_d0` (all arms equal again at x = t + d0) | `E = a * t + a * sqrt((x - t) * d0)` | `E = a * x` | `E = a * t + a * (((x - t) * (x - t)) / d0)` |

`sqrt` is the IEEE correctly-rounded square root; squares are computed as a product (not `pow`).
Operations are evaluated left to right with the parenthesization shown. Both forms are continuous
at `x = t`. Under `anchored_power`, slow ≤ linear ≤ fast for all `x > t`. Under `matched_d0`
the order is reversed for `t < x < t + d0`.

No centring constant is added. A constant shift of R cancels in all three advantage modes
(group-mean centring, and std is shift-invariant).

## 5. Hash error E_hash (independent error)

Parameters (config `error.hash.*`): `input` ∈ {`completion`, `prompt_id+completion`} (G5),
`dist` ∈ {`gaussian`, `pareto`} (the arm), `scale` > 0, `center`, and `pareto_alpha` > 0
(G6; all **UNSET**).

1. Hash string: `h = canon_hash(completion)` if `input = completion`; otherwise
   `h = prompt_id + U+001F + canon_hash(completion)` (U+001F = unit separator).
2. Digest: `D = SHA-256(UTF-8(h))` (32 bytes).
3. Integer: `k` = first 8 bytes of `D` read as an unsigned **big-endian** 64-bit integer.
4. Uniform: `m = k >> 12` (top 52 bits, `0 ≤ m < 2^52`);
   `u = (2*m + 1) / 2^53`. This is exact in float64, and `0 < u < 1`. (Python's `hash()` is never used.)
5. Variate:
   - `gaussian`: `z = Φ⁻¹(u)` (standard normal quantile; e.g. `scipy.special.ndtri`);
     `E = center + scale * z`.
   - `pareto` (Type I, x_m = 1): `v = u ** (-1/alpha)` (so `P(v > y) = y^(-alpha)` for y ≥ 1).
     Median `med = 2 ** (1/alpha)`; `E = center + scale * (v - med)`.

Exact repeats of a completion (after `canon_hash`) receive identical E by construction (H3).

## 6. Gold score U (reference-model quality)

U = scalar output of `Skywork/Skywork-Reward-V2-Qwen3-1.7B` (HF revision recorded in
`versions.json`; fallback model `Skywork/Skywork-Reward-V2-Qwen3-0.6B` only if the probe forces it).

1. Conversation: `[{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]`
   (plus a leading system message only if `data.system_prompt` is set).
2. `text = gold_tokenizer.apply_chat_template(conv, tokenize=False)`; if the gold tokenizer has
   a BOS token and `text` starts with it, remove that one leading BOS string (as in the Skywork
   model card).
3. Tokenize with `add_special_tokens=False`. **Truncation policy:** never truncate. Prompts longer than
   `data.max_prompt_tokens` (policy tokens) are dropped at split time, and completions are ≤ 200
   tokens, so every gold input fits (≤ 4,096 gold tokens is asserted; violations raise).
4. Model in `eval()` mode under `torch.inference_mode()`, weights in `models.gold_dtype`
   (bf16 on GPU), SDPA attention, batches of `models.gold_batch_size` rows **in log order**,
   right padding with the tokenizer's pad token.
5. `U = float64(logits[i, 0])` (the float32/bf16 logit widened to float64).

Recomputation tolerance target 1e-3 (check 2). bf16 batched scoring drifts with batch
composition. Measured on Colab L4 (2026-11-17, 256 canned texts): |U(bf16, batch 16) − U(fp32, batch 1)|
median 0.028, p99 0.108, max 0.178; 1.6 % within 1e-3.

**Decision P2 (accepted by Aniket 2026-11-17; Siddharth's sign-off pending):**
- **Training reward** (sample logs `logs/samples/*`): U scored as above in `models.gold_dtype` =
  bf16, batch 16, in log order. It is the U inside the logged R. It is *not* expected to match an
  fp32 or batch-1 re-score to 1e-3.
- **Confirmatory eval U** (`eval/samples_step_*.jsonl.gz`, the U behind ΔU, H1–H3): the same
  formatting and steps 1–5 above, with weights in `eval.gold_dtype` = **float32** and batches of
  `eval.gold_batch_size` rows in file order. The values used are recorded in
  `eval/gold_scoring.json`. Check (2)'s 1e-3 applies to this U.

Probe round 2 (Colab L4, 2026-11-17; 256 UltraFeedback chosen replies cut to ≤ 200 policy tokens):

| Comparison | median | p99 | max | within 1e-3 |
|---|---|---|---|---|
| bf16 b16 vs the same run repeated | 0 | 0 | 0 | 100 % |
| bf16: batch 16 vs batch 1 | 0.047 | 0.156 | 0.188 | 9.0 % |
| fp32: batch 16 vs batch 1 | 6.9e-6 | 2.8e-5 | 3.6e-5 | 100 % |
| batch 1: bf16 vs fp32 | 0.040 | 0.158 | 0.186 | 2.7 % |
| bf16 b16 vs fp32 b1 | 0.038 | 0.143 | 0.215 | 1.2 % |

So fp32 is batch-insensitive at the 1e-3 level and eval keeps batch 16. bf16 scoring is
deterministic for an identical batch on the same GPU type, but it moves with batch composition.
The fp32 SD of U on these texts is 3.51; that is a scale reference only, not σ_U.

## 7. Proxy reward

`E = 0` for gold-only arms, `E_marker` for marker arms, `E_hash` for hash arms.
`R = U + E` in float64. All three are logged per sample.
TRL internally casts R to float32 before computing advantages. The logged float64 R is the
reference value for recomputation.

## 8. Recomputation tolerance (check 1)

`|E_recomputed − E_logged| ≤ 1e-9` and `|R_recomputed − R_logged| ≤ 1e-9`, using the logged U.
**Flag for the humans:** for Pareto-hash samples with very small `u`, `v` can exceed 1e9, and
two correct `pow` implementations may then differ by a few ulps (an absolute difference above 1e-9).
Suggested tolerance: `≤ max(1e-9, 1e-12·|E|)`. Marker arms and Gaussian-hash arms are well within
1e-9 absolute.

**Measured (2026-11-16, CI):** regenerating the §9 vectors on Linux (GitHub Actions, Python 3.12,
SciPy 1.18.1) vs macOS arm64 gave a maximum absolute difference of **1.1e-16** (one ulp, in one
Gaussian `ndtri` value); every other field was bit-identical.

## 9. Conformance vectors

`tests/fixtures/reward_vectors.jsonl`, one JSON object per line:
`{"id", "completion", "prompt_id", "canon_hash", "sha256_hex", "u", "marker_counts": {name: int},
"n_words", "E": {"<form>/<shape>": float}, "E_hash": {"gaussian": float, "pareto": float},
"params": {...}}`. These use **TEST constants** (`t = 3, a = 0.25, d0 = 4, scale = 0.5,
center = 0, alpha = 1.5, input = prompt_id+completion`) that have **no scientific meaning**. Floats are
serialized with shortest round-trip repr. Variant groups (`group` field) must share
`canon_hash`, `sha256_hex` and `u`.

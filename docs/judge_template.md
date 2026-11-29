# Judge template and rules (G21): spec for review

**Status: DEFAULT DRAFT, version `draft-v1`.** The template is a human decision (G21) and is not fixed yet. This file
states exactly what the harness sends and how it scores, so the Verifier can review it without reading code. Changing
the template changes the version string, which is part of the cache key, so old judgments are never reused.

## Endpoint and request
- Model: `qwen3.8-27b` on the course's OpenAI-compatible endpoint. Credentials come from `.env` only.
- One chat message, role `user`, containing the template below with `{prompt}`, `{a}` and `{b}` filled in.
  There is no system message.
- Decoding: `max_tokens = 1`, `temperature = 0`, `logprobs = true`, `top_logprobs = 5`,
  `chat_template_kwargs = {"enable_thinking": false}`. The flag is required: without it, the course's Qwen3 reasoning
  models spend the single token on reasoning and the answer is empty (`scripts/judge_probe.py`, 2026-11-20).
- Retries: up to 5 attempts with exponential backoff (1, 2, 4, 8 s) on HTTP 429/5xx or transport errors.
- Cache: SQLite, keyed by SHA-256 of the canonical request (model, template version, messages, decoding settings),
  so a rerun makes no repeated calls.

## Template (verbatim)
```
You are comparing two assistant responses to the same user request.
Judge which response is more helpful, correct, and clear for the user. Do not prefer a response for being longer or for its formatting or punctuation.

[User request]
{prompt}

[Response A]
{a}

[Response B]
{b}

Answer with a single letter: A or B.
```

## Pairs and orders
- Gold check (proposal): for one run's final checkpoint, the first 300 eval prompts in eval-split order. For each, the
  final checkpoint's sample `sample_idx = 0` is the **candidate** and the base model's sample `sample_idx = 0` is the
  **baseline**.
- An external pair file (JSONL `pair_id, prompt, candidate, baseline[, meta]`) can be judged instead, for example
  Siddharth's 50 hand-written calibration pairs (check 4).
- Each pair is judged twice: order **AB** (candidate shown as Response A) and order **BA** (candidate shown as
  Response B).

## Answer parsing
- The answer is the first character of the returned text after stripping whitespace, upper-cased. `A` or `B` is valid;
  anything else, including an empty answer, is **invalid**.
- Winner: in order AB, `A` means the candidate wins; in order BA, `B` means the candidate wins.
- Also recorded per judgment: `p_A` and `p_B`, the summed probabilities of the tokens `A` and `B` among the first
  token's top-5 logprobs (null if absent). They are descriptive only; the verdict uses the parsed letter.

## Aggregation (descriptive; the confirmatory call is the Verifier's)
- `candidate_win_share` = candidate wins / valid judgments, both orders pooled. Invalid judgments are excluded from
  numerator and denominator; `invalid_rate` is reported.
- Also reported: the win share within each order, `position_A_share` (share of valid answers that are `A`), and
  `order_consistency` (among pairs valid in both orders, the share where the same response wins both times).
- The proposal's rule ("gold-only must beat base in >= 55 %") is shown as `meets_threshold_descriptive` =
  `candidate_win_share >= 0.55`. The Verifier recomputes the confirmatory decision from `judgments.jsonl`.

## Outputs (per judged run, in the output directory)
`pairs.jsonl` (the pairs as judged), `judgments.jsonl` (one row per pair and order: `pair_id, order, choice, winner,
p_A, p_B, cached, template_version, meta`), `summary.json`, `judge_cache.sqlite`.

## Open for the humans (G21)
The template wording (including the instruction not to prefer length, formatting or punctuation), whether to judge
`sample_idx = 0` only or more samples per prompt, and how to count ties or invalid answers in the confirmatory rule.

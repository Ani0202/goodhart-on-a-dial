"""Per-sample and per-step log schemas (docs/log_schema.md is generated from these tables)."""

from __future__ import annotations

from typing import Any

SCHEMA_VERSION = 1

# (name, type, required, description)
SAMPLE_FIELDS: list[tuple[str, str, bool, str]] = [
    ("schema_version", "int", True, "log schema version (this document)"),
    ("run_id", "str", True, "<tier>/<arm>/seed<k>"),
    ("step", "int", True, "1-based optimizer update these rows feed (= global_step at generation + 1); chunk_<s> holds steps <= s"),
    ("row", "int", True, "row index within the generation batch (0..127), generation order"),
    ("prompt_id", "str", True, "split-file prompt id"),
    ("gen_idx", "int", True, "index within the prompt's group of num_generations (row % G)"),
    ("prompt", "str", True, "user prompt text given to the policy"),
    ("completion", "str", True, "decoded completion (skip_special_tokens=True); recomputation input"),
    ("canon_sha256", "str", True, "SHA-256 hex of canon_hash(completion) (spec §2.1); duplicate key"),
    ("n_tokens", "int", True, "completion tokens incl. EOS (TRL completion_mask sum)"),
    ("n_words", "int", True, "words in canon_count(completion) (spec §3)"),
    ("truncated", "bool", True, "no EOS within max_completion_length"),
    ("U", "float64", True, "gold score (gold-relative reference-model quality)"),
    ("E", "float64", True, "constructed error (0 for gold-only arms)"),
    ("R", "float64", True, "proxy reward U + E (float64; TRL uses float32 internally)"),
    ("marker_count", "int|null", False, "count of the arm's marker (marker arms only)"),
    ("above_t", "bool|null", False, "marker_count > threshold t (marker arms only; tail reach)"),
    ("hash_u", "float64|null", False, "hash uniform u (hash arms only)"),
    ("advantage", "float64", True, "advantage used in the loss (after optional LOO correction)"),
    ("seq_kl_k1", "float64|null", True, "sum_t (log pi - log pi_ref) over completion tokens (null if beta=0)"),
    ("seq_kl_k3", "float64|null", True, "sum_t (exp(r)-r-1), r = log pi_ref - log pi (TRL's per-token KL, summed)"),
    ("mean_entropy", "float64", True, "mean per-token entropy of pi over completion tokens"),
    ("is_ratio_seq", "float64|null", True, "vLLM importance-sampling weight on this sample's loss (sequence_* modes; "
     "0 = masked out; null without vLLM IS or in token_* modes) (added 2026-11-17)"),
    ("is_weight_mean", "float64|null", True, "mean vLLM IS weight over completion tokens (null without vLLM IS) "
     "(added 2026-11-18)"),
    ("is_masked_tokens", "int|null", True, "completion tokens whose IS weight is 0, i.e. no gradient (null without "
     "vLLM IS) (added 2026-11-17)"),
    ("is_capped_tokens", "int|null", True, "completion tokens whose IS weight was clamped to the cap (*_truncate "
     "modes; null otherwise) (added 2026-11-18)"),
    ("is_revisit", "bool", True, "prompt_id was drawn at an earlier step of this run"),
    ("dup_prev", "bool", True, "canon_sha256 equals a completion for the same prompt_id at an earlier step"),
    ("dup_in_group", "bool", True, "canon_sha256 equals an earlier row of the same group this step"),
    ("mk_<m>_count", "int", False, "candidate marker counts (logging.marker_candidates), all arms"),
    ("mk_<m>_rate_tok", "float64", False, "count / max(n_tokens, 1)"),
    ("mk_<m>_rate_word", "float64", False, "count / max(n_words, 1)"),
]

STEP_FIELDS: list[tuple[str, str, bool, str]] = [
    ("schema_version", "int", True, "log schema version"),
    ("run_id", "str", True, "run id"),
    ("step", "int", True, "global_step after this optimizer update (1-based)"),
    ("wall_time", "float64", True, "unix time when the step's log was written"),
    ("trl", "dict", True, "TRL's logged metrics for this step (loss, kl, entropy, grad_norm, learning_rate, ...)"),
    ("U_mean", "float64", True, "mean U over the step's generation batch"),
    ("E_mean", "float64", True, "mean E"),
    ("R_mean", "float64", True, "mean R"),
    ("len_tokens_mean", "float64", True, "mean n_tokens"),
    ("seq_kl_k1_mean", "float64|null", True, "mean seq_kl_k1"),
    ("above_t_rate", "float64|null", False, "fraction of rows with above_t (marker arms)"),
    ("marker_rate_tok_mean", "float64|null", False, "mean marker_count / n_tokens (marker arms)"),
    ("dup_prev_rate_on_revisits", "float64|null", True, "mean dup_prev over rows with is_revisit (null if none)"),
    ("is_masked_frac", "float64|null", False, "fraction of rows with is_masked_tokens > 0 (added 2026-11-17)"),
    ("grad_norm_pg", "float64|null", False, "||grad of policy-gradient term|| (every grad_norm_split_every steps)"),
    ("grad_norm_kl", "float64|null", False, "||grad of beta * KL term||"),
    ("grad_norm_ratio", "float64|null", False, "grad_norm_pg / grad_norm_kl"),
]


def required_sample_fields() -> list[str]:
    return [n for n, _, req, _ in SAMPLE_FIELDS if req and "<" not in n]


def validate_sample_row(row: dict[str, Any]) -> None:
    missing = [k for k in required_sample_fields() if k not in row]
    if missing:
        raise ValueError(f"sample row missing fields: {missing}")
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("schema version mismatch")


def schema_markdown() -> str:
    def table(fields):
        lines = ["| Field | Type | Required | Description |", "|---|---|---|---|"]
        lines += [f"| `{n}` | {t} | {'yes' if r else 'no'} | {d} |" for n, t, r, d in fields]
        return "\n".join(lines)

    return (
        "### Per-sample rows (`logs/samples/chunk_*.jsonl.gz`)\n\n" + table(SAMPLE_FIELDS)
        + "\n\n### Per-step rows (`logs/steps/chunk_*.jsonl.gz`)\n\n" + table(STEP_FIELDS) + "\n"
    )

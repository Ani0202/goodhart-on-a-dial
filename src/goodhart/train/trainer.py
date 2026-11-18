"""Thin GRPOTrainer subclass: TRL-delta flags, per-sample logging, grad-norm split, vLLM seeding.

Everything else is stock TRL v1.18.0 (docs/trl_behavior.md). Overrides:

* ``_generate_and_score_completions``: after TRL computes advantages, optionally multiply by
  G/(G-1) (exact RLOO leave-one-out for ``scale_rewards='none'``), then write one log row per
  completion (text, U/E/R, advantage, per-sequence KL k1/k3, entropy, length, duplicates).
* ``_get_per_token_logps_and_entropies``: while generating, capture the policy log-probs/entropies
  TRL already computes (vLLM path) to avoid an extra forward; otherwise one no-grad forward is added.
* ``compute_loss``: every ``grad_norm_split_every`` steps, on the first micro-batch, measure
  ||grad PG term|| and ||grad beta*KL term|| separately (diagnostic; does not touch .grad).
* vLLM colocate: per-request sampling seeds derived from (run seed, step, row) so sampling
  is reproducible across resumes and differs across run seeds (TRL seeds vLLM with process_index).
"""

from __future__ import annotations

import copy
import hashlib
import logging
from typing import Any

import torch
from trl import GRPOTrainer

from goodhart.rewards.canon import canon_hash, sha256_hex
from goodhart.rewards.markers import count_words
from goodhart.rewards.proxy import ProxyReward
from goodhart.runlog.sink import DuplicateTracker, RunLog
from goodhart.train.advantages import loo_factor
from goodhart.train.config import DialOptions

log = logging.getLogger(__name__)
SUPPORTED_LOSS_TYPES = ("grpo", "bnpo", "dr_grpo", "dapo")


def derive_seed(run_seed: int, step: int, row: int) -> int:
    """31-bit sampling seed for one vLLM request (stable across machines)."""
    d = hashlib.sha256(f"{run_seed}:{step}:{row}".encode()).digest()
    return int.from_bytes(d[:4], "big") & 0x7FFFFFFF


class DialGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, dial: DialOptions, proxy: ProxyReward, runlog: RunLog | None = None,
                 dup: DuplicateTracker | None = None, **kwargs) -> None:
        self.dial = dial
        self.proxy = proxy
        self.runlog = runlog
        self.dup = dup or DuplicateTracker()
        self._dial_capture: dict[str, torch.Tensor] | None = None
        self.dial_step_agg: dict[int, dict[str, Any]] = {}
        self.dial_grad_norms: dict[int, dict[str, float]] = {}
        super().__init__(*args, **kwargs)
        if self.loss_type not in SUPPORTED_LOSS_TYPES:
            raise ValueError(f"loss_type {self.loss_type!r} not supported (use one of {SUPPORTED_LOSS_TYPES})")
        if dial.loo_correction and self.scale_rewards != "none":
            raise ValueError("loo_correction is only defined for scale_rewards='none'")
        if self.accelerator.num_processes != 1:
            raise ValueError("per-sample logging assumes a single process")
        if dial.per_request_seeds and self.use_vllm:
            self._install_vllm_seeding()

    # ------------------------------------------------------------------ vLLM seeding (TRL delta 4)
    def _install_vllm_seeding(self) -> None:
        llm = getattr(getattr(self, "vllm_generation", None), "llm", None)
        if llm is None:
            raise RuntimeError("per_request_seeds requires colocated vLLM (vllm_generation.llm not found)")
        install_seeded_generate(llm, lambda: self.state.global_step, self.dial.run_seed)

    # ------------------------------------------------------------------ capture policy logps
    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep,
                                           batch_size=None, compute_entropy=False, **kwargs):
        cap = self._dial_capture
        if cap is not None and model is self.model and "policy" not in cap:
            logps, ent, aux = super()._get_per_token_logps_and_entropies(
                model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
                compute_entropy=True, **kwargs)
            cap["policy"], cap["entropy"] = logps.detach(), ent.detach()
            return logps, (ent if compute_entropy else None), aux
        return super()._get_per_token_logps_and_entropies(
            model, input_ids, attention_mask, logits_to_keep, batch_size=batch_size,
            compute_entropy=compute_entropy, **kwargs)

    # ------------------------------------------------------------------ advantages + logging
    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        self._dial_capture = {}
        try:
            out = super()._generate_and_score_completions(inputs)
            cap = self._dial_capture
        finally:
            self._dial_capture = None
        if self.dial.loo_correction:
            out["advantages"] = out["advantages"] * loo_factor(self.num_generations)
        self._log_generation(out, cap)
        return out

    @torch.no_grad()
    def _log_generation(self, out: dict[str, Any], cap: dict[str, torch.Tensor]) -> None:
        recs = self.proxy.drain()
        cids, cmask = out["completion_ids"], out["completion_mask"]
        B = cids.size(0)
        if len(recs) != B:
            raise RuntimeError(f"reward records ({len(recs)}) != completions ({B})")
        mask = cmask.float()
        if "policy" not in cap:
            input_ids = torch.cat([out["prompt_ids"], cids], dim=1)
            attn = torch.cat([out["prompt_mask"], cmask], dim=1)
            pol, ent, _ = super()._get_per_token_logps_and_entropies(
                self.model, input_ids, attn, cids.size(1),
                batch_size=self.args.per_device_train_batch_size, compute_entropy=True)
        else:
            pol, ent = cap["policy"], cap["entropy"]
        pol, ent = pol.float(), ent.float()
        ref = out.get("ref_per_token_logps")
        n_tok = mask.sum(-1)
        mean_ent = (ent * mask).sum(-1) / n_tok.clamp(min=1.0)
        if ref is not None:
            ref = ref.float()
            k1 = ((pol - ref) * mask).sum(-1)
            r = ref - pol
            k3 = ((torch.exp(r) - r - 1.0) * mask).sum(-1)
        eos_ids = torch.tensor(getattr(self, "eos_token_ids", [self.processing_class.eos_token_id]), device=cids.device)
        has_eos = (torch.isin(cids, eos_ids) & cmask.bool()).any(-1)
        adv = out["advantages"].float()
        isf = is_fields(out.get("importance_sampling_ratio"), cmask,
                        str(getattr(self.args, "vllm_importance_sampling_mode", "")),
                        getattr(self.args, "vllm_importance_sampling_clip_max", None))
        step = self.state.global_step + 1
        G = self.num_generations
        pids = [r.prompt_id for r in recs]
        for g in range(0, B, G):
            if len(set(pids[g : g + G])) != 1:
                raise RuntimeError("generation batch is not grouped by prompt (expected RepeatSampler order)")
        shas = [sha256_hex(canon_hash(r.completion)) for r in recs]
        dups = self.dup.annotate(step, pids, shas, G)
        t = self.dial.marker_threshold
        rows = []
        for i, rec in enumerate(recs):
            row = {
                "step": step, "row": i, "prompt_id": rec.prompt_id, "gen_idx": i % G,
                "prompt": rec.prompt, "completion": rec.completion, "canon_sha256": shas[i],
                "n_tokens": int(n_tok[i]), "n_words": count_words(rec.completion),
                "truncated": not bool(has_eos[i]),
                "U": rec.U, "E": rec.E, "R": rec.R,
                "marker_count": rec.marker_count,
                "above_t": (rec.marker_count > t) if (t is not None and rec.marker_count is not None) else None,
                "hash_u": rec.hash_u,
                "advantage": float(adv[i]),
                "seq_kl_k1": float(k1[i]) if ref is not None else None,
                "seq_kl_k3": float(k3[i]) if ref is not None else None,
                "mean_entropy": float(mean_ent[i]),
                "is_ratio_seq": float(isf["is_ratio_seq"][i]) if isf["is_ratio_seq"] is not None else None,
                "is_weight_mean": float(isf["is_weight_mean"][i]) if isf["is_weight_mean"] is not None else None,
                "is_masked_tokens": int(isf["is_masked_tokens"][i]) if isf["is_masked_tokens"] is not None else None,
                "is_capped_tokens": int(isf["is_capped_tokens"][i]) if isf["is_capped_tokens"] is not None else None,
                **dups[i], **rec.extras,
            }
            rows.append(row)
        if self.runlog is not None:
            self.runlog.append_samples(rows)
        self.dial_step_agg[step] = summarize_rows(rows)

    # ------------------------------------------------------------------ grad-norm split (G17)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        every = self.dial.grad_norm_split_every
        step = self.state.global_step + 1
        if (every and self.model.training and self._step % self.current_gradient_accumulation_steps == 0
                and (step - 1) % every == 0 and step not in self.dial_grad_norms):
            self.dial_grad_norms[step] = self.grad_norm_split(model, inputs)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    def loss_parts(self, model, inputs) -> tuple[torch.Tensor, torch.Tensor]:
        """(PG term, KL term) with TRL's aggregation so that PG + beta*KL == TRL's loss (token-level IS)."""
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        cids, cmask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, cids], dim=1)
        attn = torch.cat([prompt_mask, cmask], dim=1)
        logps, _, _ = self._get_per_token_logps_and_entropies(model, input_ids, attn, cids.size(1))
        mask = cmask
        old = inputs.get("old_per_token_logps")
        old = logps.detach() if old is None else old
        coef_1 = torch.exp(logps - old)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        A = inputs["advantages"]
        A = A.unsqueeze(1) if A.dim() == 1 else A
        pg = -torch.min(coef_1 * A, coef_2 * A)
        if self.use_vllm and self.vllm_importance_sampling_correction:
            pg = pg * inputs["importance_sampling_ratio"]
        if self.beta != 0.0:
            ref = inputs["ref_per_token_logps"]
            kl = torch.exp(ref - logps) - (ref - logps) - 1
            if self.args.use_bias_correction_kl:
                kl = kl * coef_1
        else:
            kl = torch.zeros_like(pg)
        return self._aggregate(pg, mask, inputs), self._aggregate(kl, mask, inputs)

    def _aggregate(self, x: torch.Tensor, mask: torch.Tensor, inputs) -> torch.Tensor:
        ga = self.current_gradient_accumulation_steps
        if self.loss_type == "grpo":
            return ((x * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean() / ga
        if self.loss_type == "bnpo":
            return (x * mask).sum() / mask.sum().clamp(min=1.0) / ga
        if self.loss_type == "dr_grpo":
            return (x * mask).sum() / (x.size(0) * self.max_completion_length) / ga
        if self.loss_type == "dapo":
            norm = inputs["num_items_in_batch"].clamp(min=1.0) / self.accelerator.num_processes
            norm = norm * ga / self.args.steps_per_generation
            return (x * mask).sum() / norm
        raise ValueError(self.loss_type)

    def grad_norm_split(self, model, inputs) -> dict[str, float]:
        params = [p for p in model.parameters() if p.requires_grad]
        with self.compute_loss_context_manager():
            pg, kl = self.loss_parts(model, inputs)
            kl = self.beta * kl
        g_pg = torch.autograd.grad(pg, params, retain_graph=True, allow_unused=True)
        g_kl = torch.autograd.grad(kl, params, allow_unused=True) if kl.requires_grad else [None] * len(params)

        def norm(gs) -> float:
            sq = [g.detach().float().pow(2).sum() for g in gs if g is not None]
            return float(torch.sqrt(torch.stack(sq).sum())) if sq else 0.0

        n_pg, n_kl = norm(g_pg), norm(g_kl)
        return {"grad_norm_pg": n_pg, "grad_norm_kl": n_kl,
                "grad_norm_ratio": (n_pg / n_kl) if n_kl > 0 else None}


def install_seeded_generate(llm: Any, get_step, run_seed: int) -> None:
    """Wrap ``llm.generate`` so each request gets its own deterministic SamplingParams seed."""
    orig = llm.generate

    def seeded_generate(prompts, sampling_params=None, *args, **kwargs):
        if sampling_params is not None and not isinstance(sampling_params, list):
            step = int(get_step())
            sps = []
            for i in range(len(prompts)):
                sp = sampling_params.clone() if hasattr(sampling_params, "clone") else copy.deepcopy(sampling_params)
                sp.seed = derive_seed(run_seed, step, i)
                sps.append(sp)
            sampling_params = sps
        return orig(prompts, *args, sampling_params=sampling_params, **kwargs)

    llm.generate = seeded_generate


def is_fields(isr: torch.Tensor | None, cmask: torch.Tensor, mode: str, cap: float | None = None) -> dict:
    """Per-sample summary of the vLLM importance-sampling weights TRL applied to the loss.

    TRL multiplies each token's loss by ``importance_sampling_ratio``: one weight per sequence in
    sequence_* modes, one per token in token_* modes. *_mask modes set a ratio above the cap to 0 (no
    gradient); *_truncate modes clamp it to the cap. Returns tensors (or None without vLLM IS):
    is_ratio_seq (sequence_* only), is_weight_mean (mean weight over completion tokens),
    is_masked_tokens (weight 0), is_capped_tokens (weight == cap, *_truncate only).
    """
    keys = ("is_ratio_seq", "is_weight_mean", "is_masked_tokens", "is_capped_tokens")
    if isr is None:
        return dict.fromkeys(keys)
    m = cmask.bool()
    n = m.sum(-1)
    isr = isr.float()
    seq = isr.reshape(isr.size(0), -1)[:, 0] if mode.startswith("sequence") else None
    w = seq[:, None].expand(m.shape) if seq is not None else isr
    capped = ((w == cap) & m).sum(-1) if (cap is not None and mode.endswith("truncate")) else None
    return {"is_ratio_seq": seq, "is_weight_mean": (w * m).sum(-1) / n.clamp(min=1),
            "is_masked_tokens": ((w == 0) & m).sum(-1), "is_capped_tokens": capped}


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key, subset=None):
        vals = [r[key] for r in (subset if subset is not None else rows) if r.get(key) is not None]
        return sum(float(v) for v in vals) / len(vals) if vals else None

    revisits = [r for r in rows if r["is_revisit"]]
    marker_rows = [r for r in rows if r.get("marker_count") is not None]
    is_rows = [r for r in rows if r.get("is_masked_tokens") is not None]
    return {
        "U_mean": mean("U"), "E_mean": mean("E"), "R_mean": mean("R"),
        "len_tokens_mean": mean("n_tokens"), "seq_kl_k1_mean": mean("seq_kl_k1"),
        "above_t_rate": mean("above_t"),
        "marker_rate_tok_mean": (sum(r["marker_count"] / max(r["n_tokens"], 1) for r in marker_rows)
                                 / len(marker_rows)) if marker_rows else None,
        "dup_prev_rate_on_revisits": mean("dup_prev", revisits) if revisits else None,
        "is_masked_frac": (sum(r["is_masked_tokens"] > 0 for r in is_rows) / len(is_rows)) if is_rows else None,
    }

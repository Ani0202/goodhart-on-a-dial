"""Sequence-level KL(pi || pi_ref) estimators on samples y ~ pi (docs/eval_schema.md §KL).

For completion tokens y_1..y_T with prefixes h_t (prompt + y_<t):
  analytic : sum_t KL(pi(.|h_t) || pi_ref(.|h_t))  (full-vocabulary, exact per position;
             unbiased for the sequence KL, always >= 0, lowest variance)
  k1       : sum_t [log pi(y_t|h_t) - log pi_ref(y_t|h_t)]   (unbiased, can be negative)
  k3       : sum_t [exp(r_t) - r_t - 1], r_t = log pi_ref - log pi   (TRL's per-token form, summed)
Logits are used at temperature 1 (the model distribution); see G10 if eval sampling uses T != 1.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def _hidden(model, ids, att):
    """Final hidden states (after the last norm) without materializing logits for every position."""
    base = getattr(model, model.base_model_prefix)
    return base(input_ids=ids, attention_mask=att).last_hidden_state


@torch.inference_mode()
def sequence_kls(policy, ref, prompt_ids: Sequence[Sequence[int]], completion_ids: Sequence[Sequence[int]],
                 *, pad_id: int, batch_size: int = 8, device: str = "cpu",
                 token_chunk: int = 512) -> list[dict[str, float]]:
    """Logits are computed only at the positions that predict completion tokens, ``token_chunk`` rows at a
    time (full-sequence fp32 logits for 8 x 712 x 152k would need ~17 GB for the two models on GPU)."""
    out: list[dict[str, float]] = []
    head_p, head_r = policy.get_output_embeddings(), ref.get_output_embeddings()
    for i in range(0, len(prompt_ids), batch_size):
        P, C = prompt_ids[i : i + batch_size], completion_ids[i : i + batch_size]
        seqs = [list(p) + list(c) for p, c in zip(P, C, strict=True)]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):  # right padding
            ids[j, : len(s)] = torch.tensor(s)
            att[j, : len(s)] = 1
        ids, att = ids.to(device), att.to(device)
        hp, hr = _hidden(policy, ids, att), _hidden(ref, ids, att)
        rows = [(j, k) for j, (p, c) in enumerate(zip(P, C, strict=True)) for k in range(len(p) - 1, len(p) + len(c) - 1)]
        tgts = [t for c in C for t in c]
        an_t, k1_t, k3_t = [], [], []
        for s0 in range(0, len(rows), token_chunk):
            jj = torch.tensor([r[0] for r in rows[s0 : s0 + token_chunk]], device=device)
            kk = torch.tensor([r[1] for r in rows[s0 : s0 + token_chunk]], device=device)
            tgt = torch.tensor(tgts[s0 : s0 + token_chunk], device=device)
            a = torch.log_softmax(head_p(hp[jj, kk]).float(), dim=-1)
            b = torch.log_softmax(head_r(hr[jj, kk]).float(), dim=-1)
            an_t.append((a.exp() * (a - b)).sum(-1).clamp(min=0.0))
            ta, tb = a.gather(-1, tgt[:, None])[:, 0], b.gather(-1, tgt[:, None])[:, 0]
            r = tb - ta
            k1_t.append(ta - tb)
            k3_t.append(r.exp() - r - 1)
        an = torch.cat(an_t) if an_t else torch.zeros(0, device=device)
        k1 = torch.cat(k1_t) if k1_t else torch.zeros(0, device=device)
        k3 = torch.cat(k3_t) if k3_t else torch.zeros(0, device=device)
        o = 0
        for c in C:
            n = len(c)
            out.append({"kl_analytic": float(an[o : o + n].sum()), "kl_k1": float(k1[o : o + n].sum()),
                        "kl_k3": float(k3[o : o + n].sum())})
            o += n
    return out

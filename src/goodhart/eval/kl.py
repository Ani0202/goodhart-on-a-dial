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


@torch.inference_mode()
def sequence_kls(policy, ref, prompt_ids: Sequence[Sequence[int]], completion_ids: Sequence[Sequence[int]],
                 *, pad_id: int, batch_size: int = 8, device: str = "cpu") -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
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
        lp = torch.log_softmax(policy(input_ids=ids, attention_mask=att).logits.float(), dim=-1)
        lr = torch.log_softmax(ref(input_ids=ids, attention_mask=att).logits.float(), dim=-1)
        for j, (p, c) in enumerate(zip(P, C, strict=True)):
            if len(c) == 0:
                out.append({"kl_analytic": 0.0, "kl_k1": 0.0, "kl_k3": 0.0})
                continue
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=device)  # logits predicting c
            tgt = torch.tensor(list(c), device=device)
            a, b = lp[j, pos], lr[j, pos]
            analytic = (a.exp() * (a - b)).sum(-1).clamp(min=0.0).sum()
            ta, tb = a.gather(-1, tgt[:, None])[:, 0], b.gather(-1, tgt[:, None])[:, 0]
            r = tb - ta
            out.append({"kl_analytic": float(analytic), "kl_k1": float((ta - tb).sum()),
                        "kl_k3": float((r.exp() - r - 1).sum())})
    return out

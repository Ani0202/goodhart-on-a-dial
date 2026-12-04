"""Per-run training diagnostics promised in prereg Part H (descriptive only; no thresholds, no tests).

    python scripts/training_diagnostics.py --root SHARED_RESULTS --out reports/final/tables [--no-samples]

For every `<...>/<tier>/<arm>/seed<k>/logs/steps/chunk_*.jsonl.gz` under ROOT, writes one row with:
- clip_share: fraction of logged steps whose pre-clip grad norm (`trl.grad_norm`) exceeds the clip (Part H 3-4);
- grad_norm_median: median pre-clip grad norm;
- pg_kl_ratio_first / _median / _last: `grad_norm_ratio` = ||grad PG|| / ||grad beta*KL|| on the split steps
  (every `grad_norm_split_every` steps);
- sd_E_first25 / sd_E_last25 / sd_U_first25 / sd_U_last25: SD of E and of U over the samples of the first and last
  25 logged steps (Part H 1; needs `logs/samples`, skipped with --no-samples);
- trl_over_eval_k3_median: median of `trl_over_eval_k3` in `eval/kl_train_vs_eval.csv` (KL2 disclosure);
- dU_complete_final / complete_share_final: with --base-samples, ΔU (σ_U units) among complete (non-truncated)
  samples of the last eval step against complete base samples (prereg E4; descriptive, outcome-dependent subset).
Steps logged twice (resume) keep the last row.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics as st
from pathlib import Path

from goodhart.runlog.sink import RunLog

COLS = ["run_id", "tier", "arm", "seed", "n_steps", "clip", "clip_share", "grad_norm_median", "pg_kl_ratio_first",
        "pg_kl_ratio_median", "pg_kl_ratio_last", "sd_E_first25", "sd_E_last25", "sd_U_first25", "sd_U_last25",
        "trl_over_eval_k3_median", "complete_share_final", "dU_complete_final"]


def _sd(xs: list[float]) -> float | None:
    return st.pstdev(xs) if len(xs) > 1 else None


def complete_u(path: Path) -> tuple[list[float], int]:
    """U of the complete (non-truncated) eval samples in one samples_step file, and the file's row count."""
    us, n = [], 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                n += 1
                if not r["truncated"]:
                    us.append(float(r["U"]))
    return us, n


def run_diagnostics(run_dir: Path, clip: float, samples: bool = True, base_complete: list[float] | None = None,
                    sigma_u: float = 4.4819) -> dict:
    steps: dict[int, dict] = {}
    for r in RunLog.read(run_dir, "steps"):
        steps[int(r["step"])] = r
    order = sorted(steps)
    gn = [float(steps[s]["trl"]["grad_norm"]) for s in order if (steps[s].get("trl") or {}).get("grad_norm") is not None]
    ratios = [(s, float(steps[s]["grad_norm_ratio"])) for s in order if steps[s].get("grad_norm_ratio") is not None]
    out = {"n_steps": len(order), "clip": clip,
           "clip_share": sum(g > clip for g in gn) / len(gn) if gn else None,
           "grad_norm_median": st.median(gn) if gn else None,
           "pg_kl_ratio_first": ratios[0][1] if ratios else None,
           "pg_kl_ratio_median": st.median(r for _, r in ratios) if ratios else None,
           "pg_kl_ratio_last": ratios[-1][1] if ratios else None}
    if samples and order:
        first, last = set(order[:25]), set(order[-25:])
        acc: dict[str, dict[int, tuple]] = {"first": {}, "last": {}}
        for r in RunLog.read(run_dir, "samples"):
            s = int(r["step"])
            key = (s, r.get("prompt_id"), r.get("gen_idx"))  # a resumed step's rows replace earlier ones
            for name, S in (("first", first), ("last", last)):
                if s in S:
                    acc[name][key] = (float(r["E"]), float(r["U"]))
        for name in ("first", "last"):
            v = list(acc[name].values())
            out[f"sd_E_{name}25"] = _sd([e for e, _ in v])
            out[f"sd_U_{name}25"] = _sd([u for _, u in v])
    kp = run_dir / "eval" / "kl_train_vs_eval.csv"
    if kp.exists():
        with open(kp) as f:
            vals = [float(r["trl_over_eval_k3"]) for r in csv.DictReader(f) if r.get("trl_over_eval_k3")]
        out["trl_over_eval_k3_median"] = st.median(vals) if vals else None
    finals = sorted((run_dir / "eval").glob("samples_step_*.jsonl.gz"))
    if base_complete and finals:
        us, n = complete_u(finals[-1])
        out["complete_share_final"] = len(us) / n if n else None
        out["dU_complete_final"] = (st.mean(us) - st.mean(base_complete)) / sigma_u if us else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", type=float, default=24.0, help="training.max_grad_norm (SM1: 24)")
    ap.add_argument("--no-samples", action="store_true", help="skip SD(E)/SD(U) (reads the large sample logs)")
    ap.add_argument("--base-samples", help="base eval eval/samples_step_00000.jsonl.gz (for prereg E4)")
    ap.add_argument("--sigma-u", type=float, default=4.4819, help="σ_U of the canonical base eval (G20)")
    a = ap.parse_args()
    base_complete = complete_u(Path(a.base_samples))[0] if a.base_samples else None
    rows = []
    for d in sorted({p.parents[2] for p in Path(a.root).rglob("seed*/logs/steps/chunk_*.jsonl.gz")}):
        arm, tier = d.parent.name, d.parents[1].name
        row = {"run_id": f"{tier}/{arm}/{d.name}", "tier": tier, "arm": arm, "seed": int(d.name[4:]),
               **run_diagnostics(d, a.clip, samples=not a.no_samples, base_complete=base_complete,
                                  sigma_u=a.sigma_u)}
        rows.append({k: row.get(k) for k in COLS})
        print(row["run_id"], row["clip_share"], row["pg_kl_ratio_median"], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "training_diagnostics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'training_diagnostics.csv'} ({len(rows)} runs)")


if __name__ == "__main__":
    main()

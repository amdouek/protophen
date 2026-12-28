#!/usr/bin/env python
"""
Stage 33 (Addendum F): record the two numbers F's prose depends on.

Both are quoted in STRATIFY.md and DEVIATIONS.md, and neither was written to a
file by the scripts that first computed them. They are recomputed here so the
claims have artefacts behind them rather than only prose.

  1. sequence-cluster / library-batch confounding -- the enrichment of
     multi-member MMseqs2 clusters that sit entirely within one library batch,
     against a permutation null.
  2. effective dimensionality (participation ratio) of each profile stage.

Outputs (to --outdir):
    confound_and_dimension.json

Run:
    python scripts/33_confound_dimension.py \
        --well-map studies/orf_feasibility/results/stages/well_plate_map.csv \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --stage featselect=studies/orf_feasibility/results/stages/consensus_featselect.parquet \
        --stage sphering=studies/orf_feasibility/results/stages/consensus_sphering.parquet \
        --stage harmony=studies/orf_feasibility/results/dataset/consensus.parquet \
        --outdir studies/orf_feasibility/results/stages
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

N_PERM = 200


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--well-map", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--stage", action="append", required=True)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def participation_ratio(Y: np.ndarray) -> dict[str, float]:
    Y = (Y - Y.mean(0)) / Y.std(0).clip(min=1e-12)
    C = np.nan_to_num(np.corrcoef(Y.T), nan=0.0)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    ev_s = np.sort(ev)[::-1]
    cum = np.cumsum(ev_s) / ev.sum()
    return {"nominal_dim": int(len(ev)),
            "participation_ratio": float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12)),
            "pcs_for_80pct_var": int(np.searchsorted(cum, 0.80) + 1),
            "pcs_for_95pct_var": int(np.searchsorted(cum, 0.95) + 1)}


def main():
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    out: dict[str, object] = {"n_permutations": N_PERM, "seed": a.seed}

    wm = pd.read_csv(a.well_map)
    batch = (wm.groupby("Metadata_JCP2022")["Metadata_Plate"]
               .apply(lambda s: "|".join(sorted(set(s)))).rename("batch"))
    sp = pd.read_csv(a.splits)
    d = sp.merge(batch, on="Metadata_JCP2022").dropna(subset=["cluster"])

    sz = d.groupby("cluster").size()
    multi = set(sz[sz > 1].index)
    sub = d[d.cluster.isin(multi)]
    obs = float((sub.groupby("cluster")["batch"].nunique() == 1).mean())

    null = []
    for _ in range(N_PERM):
        perm = sub.assign(batch=rng.permutation(sub["batch"].to_numpy()))
        null.append(float((perm.groupby("cluster")["batch"].nunique() == 1).mean()))
    null = np.array(null)

    out["cluster_batch_confound"] = {
        "n_constructs": int(len(d)),
        "n_batches": int(d.batch.nunique()),
        "n_multi_member_clusters": int(len(multi)),
        "observed_frac_single_batch": obs,
        "permuted_frac_single_batch_mean": float(null.mean()),
        "permuted_frac_single_batch_sd": float(null.std()),
        "enrichment_fold": float(obs / max(null.mean(), 1e-12)),
        "permutation_p": float((null >= obs).mean()),
    }
    cb = out["cluster_batch_confound"]
    print(f"cluster/batch confound: observed {obs:.3%} vs permuted "
          f"{null.mean():.3%} (sd {null.std():.3%}) -> {cb['enrichment_fold']:.1f}x, "
          f"p < {max(cb['permutation_p'], 1/N_PERM):.3f}")

    out["effective_dimension"] = {}
    for spec in a.stage:
        name, _, path = spec.partition("=")
        c = pd.read_parquet(path)
        f = [x for x in c.columns if not x.startswith("Metadata_")]
        pr = participation_ratio(c[f].to_numpy(float))
        out["effective_dimension"][name] = pr
        print(f"  {name:12} nominal {pr['nominal_dim']:4d}  participation ratio "
              f"{pr['participation_ratio']:6.1f}  80% var in {pr['pcs_for_80pct_var']:4d} PCs")

    (a.outdir / "confound_and_dimension.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote -> {a.outdir / 'confound_and_dimension.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Stage 5: phenotypic activity gate.

Determines which ORF constructs produce a *detectable* morphological phenotype,
using replicate-retrieval mean average precision (copairs; Kalinin et al.,
Nat Commun 2025), the community-standard metric for image-based profiling.

For each construct, its replicate wells are positive pairs and all wells of other
constructs are negatives. A construct whose replicates retrieve each other better
than chance is phenotypically active.

This matters because a construct with no detectable phenotype has no signal to
predict -- including it in the primary analysis measures our ability to predict
noise, and dilutes any real effect. Published expectation is ~56% of ORF genes
active (Chandrasekaran et al., Nat Methods 2025).

Both gated and ungated results are reported downstream (README.md section 3).

Outputs (to --outdir):
    activity.csv       per-construct average precision, p-value, q-value, is_active
    activity_log.json  summary counts

Run:
    python scripts/05_activity_gate.py \
        --wells studies/orf_feasibility/results/dataset/wells_filtered.parquet \
        --outdir studies/orf_feasibility/results/activity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FDR = 0.05


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wells", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--fdr", type=float, default=FDR)
    p.add_argument("--null-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.wells}")
    df = pd.read_parquet(args.wells)
    feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
    print(f"  {len(df):,} wells x {len(feature_cols)} features")

    meta = df[["Metadata_JCP2022", "Metadata_Plate", "Metadata_Well"]].reset_index(drop=True)
    X = df[feature_cols].to_numpy(dtype=np.float32)
    del df

    # cosine similarity => L2-normalise rows
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)

    from copairs.map import average_precision

    print(f"\nComputing replicate-retrieval average precision via copairs")
    ap = average_precision(
        meta=meta,
        feats=X,
        pos_sameby=["Metadata_JCP2022"],
        pos_diffby=[],
        neg_sameby=[],
        neg_diffby=["Metadata_JCP2022"],
        batch_size=20000,
    )
    print(f"  average precision computed for {len(ap):,} wells")

    from copairs.map import mean_average_precision

    print(f"Aggregating to construct-level mAP (null_size={args.null_size})")
    m = mean_average_precision(
        ap,
        sameby=["Metadata_JCP2022"],
        null_size=args.null_size,
        threshold=args.fdr,
        seed=args.seed,
    )

    pcol = "corrected_p_value" if "corrected_p_value" in m.columns else "q_value"
    mapcol = "mean_average_precision"
    m = m.rename(columns={pcol: "q_value"})
    m["is_active"] = (m["q_value"] < args.fdr) & m[mapcol].notna()

    n_total = len(m)
    n_active = int(m["is_active"].sum())
    log = {
        "n_constructs": n_total,
        "n_active": n_active,
        "pct_active": round(n_active / n_total * 100, 2),
        "fdr": args.fdr,
        "null_size": args.null_size,
        "map_median_active": float(m.loc[m["is_active"], mapcol].median()),
        "map_median_inactive": float(m.loc[~m["is_active"], mapcol].median()),
    }

    m.to_csv(args.outdir / "activity.csv", index=False)
    (args.outdir / "activity_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nPhenotypically active: {n_active:,}/{n_total:,} "
          f"({n_active / n_total * 100:.1f}%) at FDR<{args.fdr}")
    print(f"  median mAP  active={log['map_median_active']:.3f}  "
          f"inactive={log['map_median_inactive']:.3f}")
    print(f"  (published ORF-arm expectation: ~56% of genes active)")


if __name__ == "__main__":
    main()

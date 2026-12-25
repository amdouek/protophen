#!/usr/bin/env python
"""
Stage 1: build the ORF feasibility dataset.

Joins JUMP-CP ORF Harmony-corrected well profiles to the ORF construct metadata,
applies the pre-registered inclusion criteria, and writes per-construct consensus
profiles.

Outputs (to --outdir):
    wells_filtered.parquet    well-level profiles passing QC (for the mAP gate)
    consensus.parquet         per-construct median profiles
    constructs.csv            construct table: JCP2022, transcript, symbol, QC flags
    filter_log.json           count at every filter step

Run:
    python scripts/01_build_dataset.py \
        --profiles data/raw/jump_orf/orf_harmony.parquet \
        --orf-meta data/raw/jump_orf/orf.csv.gz \
        --outdir studies/orf_feasibility/results/dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Pre-registered inclusion criteria (README.md section 3)
CODING_PREFIXES = ("NM_", "XM_")
PROT_MATCH_MIN = 95.0
MIN_REPLICATES = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles", required=True, type=Path)
    p.add_argument("--orf-meta", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument(
        "--prot-match-min",
        type=float,
        default=PROT_MATCH_MIN,
        help="Minimum Metadata_Prot_Match (sensitivity arms: 100, 90, or -1 for no filter)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    log: dict[str, object] = {"prot_match_min": args.prot_match_min}

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    print(f"Reading profiles: {args.profiles}")
    table = pq.read_table(args.profiles)
    df = table.to_pandas()
    del table

    feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
    meta_cols = [c for c in df.columns if c.startswith("Metadata_")]
    log["n_features"] = len(feature_cols)
    log["feature_cols_first_last"] = [feature_cols[0], feature_cols[-1]]
    print(f"  {len(df):,} wells x {len(feature_cols)} features; metadata {meta_cols}")

    orf = pd.read_csv(args.orf_meta)
    print(f"  ORF metadata: {len(orf):,} constructs")

    def record(step: str, frame: pd.DataFrame) -> None:
        n_constructs = frame["Metadata_JCP2022"].nunique()
        log[step] = {"wells": int(len(frame)), "constructs": int(n_constructs)}
        print(f"  {step:32} wells={len(frame):7,}  constructs={n_constructs:6,}")

    print("\nApplying pre-registered inclusion criteria:")
    df = df.merge(orf, on="Metadata_JCP2022", how="left", validate="many_to_one")
    record("00_joined", df)

    # 1. treatment wells only
    df = df[df["Metadata_pert_type"] == "trt"]
    record("01_pert_type_trt", df)

    # 2. human
    df = df[df["Metadata_Taxon_ID"].astype(str) == "9606"]
    record("02_taxon_human", df)

    # 3. protein-coding transcripts only (drops NR_ / XR_ non-coding RNAs)
    tx = df["Metadata_Transcript"].astype(str)
    df = df[tx.str.startswith(CODING_PREFIXES)]
    record("03_coding_transcript", df)

    # 4. construct fidelity to reference protein
    if args.prot_match_min >= 0:
        pm = pd.to_numeric(df["Metadata_Prot_Match"], errors="coerce")
        df = df[pm >= args.prot_match_min]
        record(f"04_prot_match_ge_{args.prot_match_min:g}", df)
    else:
        record("04_prot_match_nofilter", df)

    # 6. replicate depth (length filter applied in stage 2, once sequences exist)
    counts = df["Metadata_JCP2022"].value_counts()
    keep = counts[counts >= MIN_REPLICATES].index
    df = df[df["Metadata_JCP2022"].isin(keep)]
    record(f"06_min_{MIN_REPLICATES}_replicates", df)

    # ------------------------------------------------------------------
    # Consensus profiles: median across replicate wells, per construct
    # ------------------------------------------------------------------
    print("\nBuilding per-construct consensus profiles (median across wells)")
    consensus = df.groupby("Metadata_JCP2022", observed=True)[feature_cols].median()
    consensus = consensus.reset_index()
    print(f"  consensus: {len(consensus):,} constructs x {len(feature_cols)} features")

    nan_frac = consensus[feature_cols].isna().to_numpy().mean()
    log["consensus_nan_fraction"] = float(nan_frac)
    print(f"  NaN fraction in consensus: {nan_frac:.6f}")

    # ------------------------------------------------------------------
    # Construct table
    # ------------------------------------------------------------------
    keep_meta = [
        "Metadata_JCP2022",
        "Metadata_Transcript",
        "Metadata_Symbol",
        "Metadata_NCBI_Gene_ID",
        "Metadata_Prot_Match",
        "Metadata_Insert_Length",
        "Metadata_Name",
    ]
    constructs = (
        df[keep_meta]
        .drop_duplicates(subset="Metadata_JCP2022")
        .reset_index(drop=True)
    )
    constructs["n_replicate_wells"] = constructs["Metadata_JCP2022"].map(
        df["Metadata_JCP2022"].value_counts()
    )
    constructs["n_plates"] = constructs["Metadata_JCP2022"].map(
        df.groupby("Metadata_JCP2022", observed=True)["Metadata_Plate"].nunique()
    )

    log["n_constructs_final"] = int(len(constructs))
    log["n_genes_final"] = int(constructs["Metadata_NCBI_Gene_ID"].nunique())
    log["n_transcripts_final"] = int(constructs["Metadata_Transcript"].nunique())
    log["replicate_wells_median"] = float(constructs["n_replicate_wells"].median())

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------
    print(f"\nWriting to {args.outdir}")
    df.to_parquet(args.outdir / "wells_filtered.parquet", index=False)
    consensus.to_parquet(args.outdir / "consensus.parquet", index=False)
    constructs.to_csv(args.outdir / "constructs.csv", index=False)
    (args.outdir / "filter_log.json").write_text(json.dumps(log, indent=2))

    print(
        f"\nFinal: {log['n_constructs_final']:,} constructs "
        f"({log['n_genes_final']:,} genes, {log['n_transcripts_final']:,} transcripts), "
        f"median {log['replicate_wells_median']:.0f} replicate wells"
    )


if __name__ == "__main__":
    main()

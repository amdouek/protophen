#!/usr/bin/env python
"""
Stage 3: build the two cross-validation split regimes.

    random    -- constructs assigned to folds at random
    homology  -- MMseqs2 clusters assigned whole to a fold, so no test protein
                 has a detectable homolog anywhere in training

The gap between these two is a co-primary result of the study (README.md
section 5), so they are produced together, from the same constructs, with the
same fold count and seed.

Outputs (to --outdir):
    clusters.tsv      MMseqs2 cluster membership
    splits.csv        JCP2022 -> {random_fold, homology_fold, cluster}
    splits_log.json   cluster size distribution and fold balance

Run:
    python scripts/03_make_splits.py \
        --fasta studies/orf_feasibility/results/dataset/sequences.fasta \
        --outdir studies/orf_feasibility/results/splits
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Pre-registered clustering thresholds (README.md section 5)
MIN_SEQ_ID = 0.3
COVERAGE = 0.8
N_FOLDS = 5
SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--min-seq-id", type=float, default=MIN_SEQ_ID)
    p.add_argument("--coverage", type=float, default=COVERAGE)
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def run_mmseqs(fasta: Path, outdir: Path, min_seq_id: float, coverage: float) -> pd.DataFrame:
    """Cluster sequences with MMseqs2; return a {member -> representative} table."""
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "clu"
        cmd = [
            "mmseqs", "easy-cluster",
            str(fasta), str(prefix), str(Path(tmp) / "work"),
            "--min-seq-id", str(min_seq_id),
            "-c", str(coverage),
            "--cov-mode", "0",       # bidirectional coverage
            "--cluster-mode", "0",   # greedy set cover
            "-v", "1",
        ]
        print("  " + " ".join(cmd))
        subprocess.run(cmd, check=True)

        tsv = Path(f"{prefix}_cluster.tsv")
        clusters = pd.read_csv(tsv, sep="\t", header=None, names=["cluster", "member"])
        clusters.to_csv(outdir / "clusters.tsv", sep="\t", index=False)
    return clusters


def assign_group_folds(
    group_sizes: pd.Series, n_folds: int, rng: np.random.Generator
) -> dict[str, int]:
    """Greedy balanced assignment: largest groups first into the lightest fold.

    Keeps fold sizes close despite highly uneven cluster sizes, which matters
    because retrieval metrics depend on the size of the candidate pool.
    """
    order = group_sizes.sort_values(ascending=False).index.to_numpy()
    # break ties among equal-sized groups reproducibly but not alphabetically
    rng.shuffle(order)
    order = sorted(order, key=lambda g: -group_sizes[g])

    loads = np.zeros(n_folds, dtype=int)
    assignment: dict[str, int] = {}
    for g in order:
        f = int(np.argmin(loads))
        assignment[g] = f
        loads[f] += int(group_sizes[g])
    return assignment


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    log: dict[str, object] = {
        "min_seq_id": args.min_seq_id,
        "coverage": args.coverage,
        "n_folds": args.n_folds,
        "seed": args.seed,
    }

    ids = [l[1:].strip() for l in args.fasta.read_text().splitlines() if l.startswith(">")]
    print(f"{len(ids):,} sequences")
    log["n_sequences"] = len(ids)

    print(f"\nClustering at {args.min_seq_id:.0%} identity / {args.coverage:.0%} coverage")
    clusters = run_mmseqs(args.fasta, args.outdir, args.min_seq_id, args.coverage)
    member_to_cluster = dict(zip(clusters["member"], clusters["cluster"]))

    missing = [i for i in ids if i not in member_to_cluster]
    for i in missing:  # singletons MMseqs2 may omit
        member_to_cluster[i] = i
    if missing:
        print(f"  {len(missing):,} sequences not in cluster table, treated as singletons")

    df = pd.DataFrame({"Metadata_JCP2022": ids})
    df["cluster"] = df["Metadata_JCP2022"].map(member_to_cluster)

    sizes = df["cluster"].value_counts()
    log["n_clusters"] = int(len(sizes))
    log["cluster_size_max"] = int(sizes.max())
    log["cluster_size_median"] = float(sizes.median())
    log["n_singleton_clusters"] = int((sizes == 1).sum())
    log["pct_in_singletons"] = float((sizes == 1).sum() / len(df) * 100)
    print(f"  {len(sizes):,} clusters; largest={sizes.max()}, "
          f"singletons={int((sizes == 1).sum()):,} "
          f"({(sizes == 1).sum() / len(df) * 100:.1f}% of sequences)")

    # ---- homology-disjoint folds: whole clusters ----
    cluster_fold = assign_group_folds(sizes, args.n_folds, rng)
    df["homology_fold"] = df["cluster"].map(cluster_fold)

    # ---- random folds: constructs independently ----
    df["random_fold"] = rng.integers(0, args.n_folds, size=len(df))

    log["fold_sizes_homology"] = df["homology_fold"].value_counts().sort_index().to_dict()
    log["fold_sizes_random"] = df["random_fold"].value_counts().sort_index().to_dict()

    # ---- the leakage each regime permits ----
    # how many test constructs have a same-cluster partner in training?
    leak_random, leak_homology = [], []
    for f in range(args.n_folds):
        for name, col, acc in (
            ("random", "random_fold", leak_random),
            ("homology", "homology_fold", leak_homology),
        ):
            test = df[df[col] == f]
            train_clusters = set(df[df[col] != f]["cluster"])
            acc.append(float(test["cluster"].isin(train_clusters).mean()))

    log["mean_test_frac_with_train_homolog"] = {
        "random": float(np.mean(leak_random)),
        "homology": float(np.mean(leak_homology)),
    }
    print(f"\nTest constructs having a >={args.min_seq_id:.0%}-identity homolog in train:")
    print(f"  random split   : {np.mean(leak_random) * 100:5.1f}%")
    print(f"  homology split : {np.mean(leak_homology) * 100:5.1f}%")

    df.to_csv(args.outdir / "splits.csv", index=False)
    (args.outdir / "splits_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"\nWrote splits to {args.outdir}")


if __name__ == "__main__":
    main()

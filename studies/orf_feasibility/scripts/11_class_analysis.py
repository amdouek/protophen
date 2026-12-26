#!/usr/bin/env python
"""
Stage 11: which constructs carry the signal (DEVIATIONS A3).

The question is tempting and the obvious way to answer it is wrong. Taking the
best-predicted constructs and running GO enrichment would produce a confident,
publishable-looking list that means nothing, because at least four things other
than biology generate the same enrichment: class imbalance, protein length,
phenotypic magnitude, and GO annotation bias toward well-studied genes.

So this script does not ask "what is enriched among well-predicted constructs".
It asks a narrower question that the data can actually answer:

    Does a construct's class predict how much the *model* improves on its own
    shuffled control, beyond what length and phenotypic magnitude explain?

Three guards, all fixed in DEVIATIONS.md A3 before any of this ran:

  1. The statistic is paired per construct: d_i = rank_pct(model) -
     rank_pct(shuffled), on the identical split. Any baseline retrievability a
     class enjoys for non-sequence reasons appears in both terms and cancels.
  2. The null is a permutation of class labels (not of d), which preserves class
     size exactly and so is immune to the imbalance hazard.
  3. The effect is recomputed after residualising d on log length -- mandatory,
     per A3 -- and again on log length plus log profile norm. A class effect
     that does not survive is reported as length or magnitude, not biology.

Sign convention: `advantage` = -mean(d), so positive means the class is
predicted *better* than its shuffled control. Lower rank_pct is better.

Nothing here licenses a mechanistic claim. The most it supports is "the effect
is not uniform across protein classes, and the non-uniformity is not explained
by length or by how large a phenotype the construct produces."

Outputs (to --outdir): class_effects.csv, class_log.json

Run:
    python scripts/11_class_analysis.py \
        --ranks studies/orf_feasibility/results/benchmark/per_construct_ranks.csv.gz \
        --annotations studies/orf_feasibility/results/annotation/annotations.csv \
        --sequences studies/orf_feasibility/results/dataset/sequences.csv \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --outdir studies/orf_feasibility/results/classes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
MIN_CLASS_SIZE = 200
N_PERM = 10000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--sequences", required=True, type=Path)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--representation", default="esm2_meanvar")
    p.add_argument("--regime", default="homology")
    p.add_argument("--gate", default="all")
    p.add_argument("--n-perm", type=int, default=N_PERM)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, pvals[i] * n / k)
        adj[i] = prev
    return adj


def residualise(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Return y with the linear effect of X (plus intercept) removed."""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def perm_test(d: np.ndarray, in_class: np.ndarray, n_perm: int,
              rng: np.random.Generator) -> tuple[float, float]:
    """Two-sided permutation test on the in/out mean difference of d.

    Class labels are permuted, so class size is preserved exactly and the
    imbalance hazard cannot inflate the result."""
    k = int(in_class.sum())
    obs = d[in_class].mean() - d[~in_class].mean()
    n = len(d)
    idx = np.arange(n)
    null = np.empty(n_perm)
    for i in range(n_perm):
        sel = rng.choice(idx, size=k, replace=False)
        mask = np.zeros(n, dtype=bool)
        mask[sel] = True
        null[i] = d[mask].mean() - d[~mask].mean()
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return float(obs), float(p)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rk = pd.read_csv(args.ranks)
    rk = rk[(rk["representation"] == args.representation)
            & (rk["regime"] == args.regime)
            & (rk["gate"] == args.gate)]
    if rk.empty:
        raise SystemExit(f"no rows for rep={args.representation} "
                         f"regime={args.regime} gate={args.gate}")

    wide = rk.pivot_table(index="Metadata_JCP2022", columns="arm",
                          values="rank_pct", aggfunc="first")
    wide = wide.dropna(subset=["model", "shuffled"])
    wide["d"] = wide["model"] - wide["shuffled"]
    print(f"{len(wide):,} constructs with paired model/shuffled ranks "
          f"({args.representation}, {args.regime}, gate={args.gate})")

    ann = pd.read_csv(args.annotations).set_index("Metadata_JCP2022")
    seqs = pd.read_csv(args.sequences).set_index("Metadata_JCP2022")
    seqs = seqs[seqs["sequence"].notna()]

    con = pd.read_parquet(args.consensus).set_index("Metadata_JCP2022")
    fcols = [c for c in con.columns if not c.startswith("Metadata_")]
    pnorm = pd.Series(np.linalg.norm(con[fcols].to_numpy(dtype=np.float64), axis=1),
                      index=con.index, name="profile_norm")

    df = (wide.join(ann[CLASSES + ["has_go"]], how="inner")
               .join(seqs["sequence"].str.len().rename("length"), how="inner")
               .join(pnorm, how="inner"))
    df = df[df["has_go"].astype(bool)]
    df["log_len"] = np.log10(df["length"].astype(float))
    df["log_norm"] = np.log10(df["profile_norm"].clip(lower=1e-12))
    print(f"{len(df):,} constructs with GO, length and profile norm\n")

    d_raw = df["d"].to_numpy(dtype=np.float64)
    d_len = residualise(d_raw, df[["log_len"]].to_numpy(dtype=np.float64))
    d_both = residualise(d_raw, df[["log_len", "log_norm"]].to_numpy(dtype=np.float64))

    rows = []
    for c in CLASSES:
        m = df[c].astype(bool).to_numpy()
        n_in = int(m.sum())
        if n_in < MIN_CLASS_SIZE or (len(m) - n_in) < MIN_CLASS_SIZE:
            rows.append({"class": c, "n_in": n_in, "status": "underpowered"})
            print(f"{c:16} n={n_in:5,}  UNDERPOWERED (min {MIN_CLASS_SIZE})")
            continue

        o_raw, p_raw = perm_test(d_raw, m, args.n_perm, rng)
        o_len, p_len = perm_test(d_len, m, args.n_perm, rng)
        o_both, p_both = perm_test(d_both, m, args.n_perm, rng)

        rows.append({
            "class": c, "n_in": n_in, "n_out": int(len(m) - n_in), "status": "tested",
            # advantage: positive = better predicted than its own shuffled control
            "advantage_raw": -o_raw,
            "advantage_len_adj": -o_len,
            "advantage_len_norm_adj": -o_both,
            "p_raw": p_raw, "p_len_adj": p_len, "p_len_norm_adj": p_both,
            "rank_pct_model_in": float(df.loc[m, "model"].mean()),
            "rank_pct_model_out": float(df.loc[~m, "model"].mean()),
            "rank_pct_shuf_in": float(df.loc[m, "shuffled"].mean()),
            "median_len_in": float(df.loc[m, "length"].median()),
            "median_len_out": float(df.loc[~m, "length"].median()),
            "median_norm_in": float(df.loc[m, "profile_norm"].median()),
            "median_norm_out": float(df.loc[~m, "profile_norm"].median()),
        })
        print(f"{c:16} n={n_in:5,}  advantage raw={-o_raw:+.4f} (p={p_raw:.4f})  "
              f"len-adj={-o_len:+.4f} (p={p_len:.4f})  "
              f"len+norm-adj={-o_both:+.4f} (p={p_both:.4f})")

    res = pd.DataFrame(rows)
    tested = res["status"] == "tested"
    for col in ("p_raw", "p_len_adj", "p_len_norm_adj"):
        res.loc[tested, col.replace("p_", "q_")] = bh(res.loc[tested, col].to_numpy())
    res.to_csv(args.outdir / "class_effects.csv", index=False)

    # How much of d is length and magnitude alone?
    r_len = np.corrcoef(df["log_len"], d_raw)[0, 1]
    r_norm = np.corrcoef(df["log_norm"], d_raw)[0, 1]
    log = {
        "representation": args.representation, "regime": args.regime,
        "gate": args.gate, "n_constructs": int(len(df)), "n_perm": args.n_perm,
        "mean_d": float(d_raw.mean()),
        "corr_d_log_length": float(r_len),
        "corr_d_log_profile_norm": float(r_norm),
        "var_explained_by_length_pct": round(100 * r_len ** 2, 2),
        "var_explained_by_norm_pct": round(100 * r_norm ** 2, 2),
        "min_class_size": MIN_CLASS_SIZE,
        "note": ("advantage = -(mean d in-class - mean d out-of-class); "
                 "d = rank_pct(model) - rank_pct(shuffled); positive advantage "
                 "means better predicted. Permutation is over class labels."),
    }
    (args.outdir / "class_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nmean d (model - shuffled) = {d_raw.mean():+.4f}  "
          f"(negative = model beats its control)")
    print(f"corr(d, log length)      = {r_len:+.3f}  "
          f"({100 * r_len**2:.1f}% of variance)")
    print(f"corr(d, log profile norm)= {r_norm:+.3f}  "
          f"({100 * r_norm**2:.1f}% of variance)")
    print(f"\n-> {args.outdir / 'class_effects.csv'}")


if __name__ == "__main__":
    main()

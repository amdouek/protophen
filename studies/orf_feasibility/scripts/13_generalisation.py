#!/usr/bin/env python
"""
Stage 13: does the model need to have *seen* the family? (DEVIATIONS Addendum B)

A3 found transcription factors are predicted better than other classes, and
FOLLOWUPS.md attached an interpretation: that the model recognises broad
functional families rather than individual proteins, so de novo designs -- which
share no lineage with anything in training -- cannot benefit.

That was post-hoc, attached to a correlation, and it is the claim that most
constrains what this project can become. So it is tested here rather than
asserted.

B1 -- leave-one-class-out
    Remove every member of a class from training, test on its members. The
    comparison is only meaningful against a *size-matched* removal of the same
    number of random constructs: dropping 695 transcription factors also drops
    695 training examples, and without that control the analysis cannot tell a
    mechanism from a sample-size effect.

    The retrieval pool is held constant across conditions -- predictions are
    made for every construct in the test fold and scored only on the class
    members, ranked against the full fold -- so nothing moves because the pool
    got smaller.

B2 -- degradation vs distance from training
    For each held-out construct, cosine distance to its nearest *training*
    neighbour in ESM-2 space against its rank percentile. This is calibration,
    not a result: it is the instrument to apply later to published de novo
    sequences, so their expected performance can be read off a curve fitted
    where ground truth exists.

Outputs (to --outdir): loco.csv, loco_log.json, distance_curve.csv

Run:
    python scripts/13_generalisation.py \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --representations studies/orf_feasibility/results/representations \
        --annotations studies/orf_feasibility/results/annotation/annotations.csv \
        --outdir studies/orf_feasibility/results/generalisation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
MIN_CLASS_SIZE = 200
ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
N_DIST_BINS = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--representations", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--rep", default="esm2_meanvar")
    p.add_argument("--dist-rep", default="esm2_mean",
                   help="representation the distance curve is measured in")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-loco", action="store_true")
    return p.parse_args()


def fit_ridge(Xtr, Ytr, Xte, rng):
    n = len(Xtr)
    inner = rng.integers(0, 3, size=n)
    best_a, best_s = ALPHA_GRID[0], -np.inf
    for a in ALPHA_GRID:
        sc = []
        for k in range(3):
            t, v = inner != k, inner == k
            if v.sum() == 0 or t.sum() == 0:
                continue
            pv = Ridge(alpha=a).fit(Xtr[t], Ytr[t]).predict(Xtr[v])
            ss_res = ((Ytr[v] - pv) ** 2).sum()
            ss_tot = ((Ytr[v] - Ytr[t].mean(0)) ** 2).sum()
            sc.append(1.0 - ss_res / max(ss_tot, 1e-12))
        s = float(np.mean(sc)) if sc else -np.inf
        if s > best_s:
            best_a, best_s = a, s
    return Ridge(alpha=best_a).fit(Xtr, Ytr).predict(Xte), best_a


def ranks_within_pool(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Rank of each construct's own profile against the whole pool (1 = best)."""
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T
    return (sim > np.diag(sim)[:, None]).sum(axis=1) + 1


# ---------------------------------------------------------------------------

def leave_one_class_out(X, Y, S, ann, ids, rng, outdir) -> pd.DataFrame:
    folds = sorted(S["homology_fold"].unique())
    rows = []
    per: list[pd.DataFrame] = []   # per-construct ranks, for the C2 benchmark

    sizes = {c: int(ann[c].sum()) for c in CLASSES}
    testable = [c for c in CLASSES if sizes[c] >= MIN_CLASS_SIZE]
    print(f"classes tested: {', '.join(testable)}\n")

    for c in testable:
        in_class = ann[c].to_numpy(dtype=bool)
        # overlap with the other classes, reported so no effect is read without it
        overlap = {o: float((in_class & ann[o].to_numpy(dtype=bool)).sum() /
                            max(in_class.sum(), 1))
                   for o in CLASSES if o != c}
        print(f"=== {c}  (n={in_class.sum():,}) ===")

        for f in folds:
            te = (S["homology_fold"] == f).to_numpy()
            tr_full = ~te
            te_class = te & in_class
            if te_class.sum() < 20:
                continue

            # size-matched: drop as many random *training* constructs as the
            # class contributes to training, so "class absent" is separable
            # from "less data"
            n_drop = int((tr_full & in_class).sum())
            tr_idx = np.flatnonzero(tr_full)
            drop = rng.choice(tr_idx, size=min(n_drop, len(tr_idx) - 100),
                              replace=False)
            tr_matched = tr_full.copy()
            tr_matched[drop] = False

            conditions = {
                "full": tr_full,
                "class_removed": tr_full & ~in_class,
                "size_matched": tr_matched,
            }

            for name, tr in conditions.items():
                if tr.sum() < 200:
                    continue
                sc = StandardScaler().fit(X[tr])
                pred, alpha = fit_ridge(sc.transform(X[tr]), Y[tr],
                                        sc.transform(X[te]), rng)
                # pool held constant: rank within the whole test fold
                rk = ranks_within_pool(pred, Y[te])
                n_pool = int(te.sum())
                sel = in_class[te]                   # class members within fold
                rows.append({
                    "class": c, "fold": int(f), "condition": name,
                    "n_train": int(tr.sum()), "n_class_test": int(sel.sum()),
                    "n_pool": n_pool, "alpha": alpha,
                    "rank_pct": float(np.mean(rk[sel] / n_pool)),
                    "top10": float(np.mean(rk[sel] <= 10)),
                    "rank_pct_rest": float(np.mean(rk[~sel] / n_pool)),
                })

                te_ids = [ids[i] for i in np.flatnonzero(te)]
                per.append(pd.DataFrame({
                    "Metadata_JCP2022": [te_ids[i] for i in np.flatnonzero(sel)],
                    "class": c, "fold": int(f), "condition": name,
                    "rank_pct": rk[sel] / n_pool, "n_pool": n_pool,
                    "n_train": int(tr.sum())}))

                # shuffled control on the identical split
                perm = rng.permutation(int(tr.sum()))
                pred_s, _ = fit_ridge(sc.transform(X[tr]), Y[tr][perm],
                                      sc.transform(X[te]), rng)
                rk_s = ranks_within_pool(pred_s, Y[te])
                rows.append({
                    "class": c, "fold": int(f), "condition": f"{name}__shuffled",
                    "n_train": int(tr.sum()), "n_class_test": int(sel.sum()),
                    "n_pool": n_pool, "alpha": np.nan,
                    "rank_pct": float(np.mean(rk_s[sel] / n_pool)),
                    "top10": float(np.mean(rk_s[sel] <= 10)),
                    "rank_pct_rest": float(np.mean(rk_s[~sel] / n_pool)),
                })

        sub = pd.DataFrame([r for r in rows if r["class"] == c])
        if not sub.empty:
            g = sub.groupby("condition")["rank_pct"].mean()
            print("   " + "  ".join(f"{k}={v:.4f}" for k, v in g.items()
                                    if "shuffled" not in k))
        rows[-1]["overlap"] = json.dumps(
            {k: round(v, 3) for k, v in sorted(overlap.items(),
                                               key=lambda kv: -kv[1])[:3]})

    if per:
        pd.concat(per, ignore_index=True).to_csv(
            outdir / "loco_per_construct.csv.gz", index=False, compression="gzip")
    return pd.DataFrame(rows)


def distance_curve(Xd, Y, S, ids, rng) -> pd.DataFrame:
    """Rank percentile against distance to the nearest training neighbour."""
    Xn = Xd / np.linalg.norm(Xd, axis=1, keepdims=True).clip(min=1e-12)
    folds = sorted(S["homology_fold"].unique())
    recs = []

    for f in folds:
        te = (S["homology_fold"] == f).to_numpy()
        tr = ~te
        sc = StandardScaler().fit(Xd[tr])
        pred, _ = fit_ridge(sc.transform(Xd[tr]), Y[tr], sc.transform(Xd[te]), rng)
        rk = ranks_within_pool(pred, Y[te])
        n_pool = int(te.sum())

        perm = rng.permutation(int(tr.sum()))
        pred_s, _ = fit_ridge(sc.transform(Xd[tr]), Y[tr][perm],
                              sc.transform(Xd[te]), rng)
        rk_s = ranks_within_pool(pred_s, Y[te])

        # nearest training neighbour in embedding space, in chunks
        te_i, tr_i = np.flatnonzero(te), np.flatnonzero(tr)
        nn = np.empty(len(te_i))
        for s in range(0, len(te_i), 512):
            blk = Xn[te_i[s:s + 512]] @ Xn[tr_i].T
            nn[s:s + 512] = 1.0 - blk.max(axis=1)        # cosine distance
        recs.append(pd.DataFrame({
            "Metadata_JCP2022": [ids[i] for i in te_i], "fold": int(f),
            "nn_distance": nn, "rank_pct": rk / n_pool,
            "rank_pct_shuffled": rk_s / n_pool}))

    d = pd.concat(recs, ignore_index=True)
    qs = np.quantile(d["nn_distance"], np.linspace(0, 1, N_DIST_BINS + 1))
    qs[-1] += 1e-9
    d["bin"] = np.digitize(d["nn_distance"], qs[1:-1])
    curve = (d.groupby("bin")
               .agg(n=("rank_pct", "size"),
                    dist_lo=("nn_distance", "min"),
                    dist_med=("nn_distance", "median"),
                    dist_hi=("nn_distance", "max"),
                    rank_pct=("rank_pct", "mean"),
                    rank_pct_sd=("rank_pct", "std"),
                    shuffled=("rank_pct_shuffled", "mean"))
               .reset_index())
    curve["advantage"] = 0.5 - curve["rank_pct"]
    return curve, d


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    consensus = pd.read_parquet(args.consensus)
    fcols = [c for c in consensus.columns if not c.startswith("Metadata_")]
    consensus = consensus.set_index("Metadata_JCP2022")
    splits = pd.read_csv(args.splits).set_index("Metadata_JCP2022")
    ann = pd.read_csv(args.annotations).set_index("Metadata_JCP2022")
    ann = ann[ann["has_go"].astype(bool)]

    z = np.load(args.representations / f"{args.rep}.npz", allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    zd = np.load(args.representations / f"{args.dist_rep}.npz", allow_pickle=True)
    repd = pd.DataFrame(zd["X"], index=[str(i) for i in zd["ids"]])

    ids = sorted(set(consensus.index) & set(splits.index)
                 & set(rep.index) & set(ann.index))
    print(f"cohort: {len(ids):,} constructs with GO, splits and {args.rep}\n")

    X = rep.loc[ids].to_numpy(dtype=np.float64)
    Xd = repd.loc[ids].to_numpy(dtype=np.float64)
    Y = consensus.loc[ids, fcols].to_numpy(dtype=np.float64)
    S = splits.loc[ids]
    A = ann.loc[ids]

    if not args.skip_loco:
        print("B1 -- leave-one-class-out\n")
        loco = leave_one_class_out(X, Y, S, A, ids, rng, args.outdir)
        loco.to_csv(args.outdir / "loco.csv", index=False)
        print(f"\n-> {args.outdir / 'loco.csv'}")

    print("\nB2 -- degradation vs distance from training")
    curve, per = distance_curve(Xd, Y, S, ids, rng)
    curve.to_csv(args.outdir / "distance_curve.csv", index=False)
    per.to_csv(args.outdir / "distance_per_construct.csv.gz",
               index=False, compression="gzip")
    print(curve[["bin", "n", "dist_med", "rank_pct", "shuffled", "advantage"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    (args.outdir / "generalisation_log.json").write_text(json.dumps({
        "rep": args.rep, "dist_rep": args.dist_rep, "n_constructs": len(ids),
        "classes_tested": [c for c in CLASSES if int(A[c].sum()) >= MIN_CLASS_SIZE],
        "min_class_size": MIN_CLASS_SIZE, "n_dist_bins": N_DIST_BINS,
        "seed": args.seed,
    }, indent=2))
    print(f"\n-> {args.outdir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Stage 6: the benchmark.

Fits each representation to the per-construct Cell Painting consensus profile
under both split regimes, and evaluates with the pre-registered endpoints
(README.md section 6).

Primary endpoint is RETRIEVAL, not R^2. Against a 722-dimensional correlated
target, R^2 is dominated by the global mean profile: a model that predicts the
training mean for every construct scores respectably while having learned
nothing construct-specific. Retrieval asks the question we actually care about --
does the prediction carry information about *which* protein this was?

Co-primary is the gap between the random and homology-disjoint splits, which
quantifies how much apparent performance is homology leakage.

Outputs (to --outdir):
    results.csv        one row per (representation, regime, fold)
    summary.csv        aggregated over folds, with chance baselines
    benchmark_log.json run configuration

Run:
    python scripts/06_benchmark.py \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --representations studies/orf_feasibility/results/representations \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --activity studies/orf_feasibility/results/activity/activity.csv \
        --outdir studies/orf_feasibility/results/benchmark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
REPRESENTATIONS = ["length", "aa_comp", "physchem", "esm2_mean", "esm2_meanvar"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--representations", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--activity", type=Path, default=None)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--reps", nargs="*", default=None)
    p.add_argument("--gate", choices=["active", "all", "both"], default="both")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def per_construct_ranks(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Rank of each construct's own profile among all test profiles (1 = best)."""
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T
    diag = np.diag(sim)[:, None]
    return (sim > diag).sum(axis=1) + 1


def retrieval_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Rank each construct's true profile against all others by cosine to its prediction."""
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T                                   # (n_test, n_test)
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]
    # rank 1 = best. Count strictly-better competitors, +1.
    ranks = (sim > diag).sum(axis=1) + 1
    return {
        "n_test": int(n),
        "top1": float((ranks == 1).mean()),
        "top10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "median_rank": float(np.median(ranks)),
        "rank_pct": float(np.mean(ranks / n)),       # 0.5 under chance
        "cosine_self": float(np.mean(diag)),
        # chance expectations for this n
        "top1_chance": 1.0 / n,
        "top10_chance": min(10.0 / n, 1.0),
        "mrr_chance": float(np.sum(1.0 / np.arange(1, n + 1)) / n),
    }


def r2_metrics(pred: np.ndarray, true: np.ndarray, train_mean: np.ndarray) -> dict[str, float]:
    """Per-feature R^2 against the *training mean* baseline, reported as a distribution."""
    ss_res = ((true - pred) ** 2).sum(axis=0)
    ss_tot = ((true - train_mean) ** 2).sum(axis=0).clip(min=1e-12)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "r2_mean": float(r2.mean()),
        "r2_median": float(np.median(r2)),
        "r2_p90": float(np.percentile(r2, 90)),
        "r2_frac_positive": float((r2 > 0).mean()),
    }


def fit_ridge(Xtr, Ytr, Xte, alphas, rng) -> np.ndarray:
    """Ridge with alpha chosen by a 3-fold inner CV on the training set only."""
    n = len(Xtr)
    inner = rng.integers(0, 3, size=n)
    best_alpha, best_score = alphas[0], -np.inf
    for a in alphas:
        scores = []
        for k in range(3):
            tr, va = inner != k, inner == k
            if va.sum() == 0 or tr.sum() == 0:
                continue
            m = Ridge(alpha=a).fit(Xtr[tr], Ytr[tr])
            pv = m.predict(Xtr[va])
            ss_res = ((Ytr[va] - pv) ** 2).sum()
            ss_tot = ((Ytr[va] - Ytr[tr].mean(axis=0)) ** 2).sum()
            scores.append(1.0 - ss_res / max(ss_tot, 1e-12))
        s = float(np.mean(scores)) if scores else -np.inf
        if s > best_score:
            best_alpha, best_score = a, s
    return Ridge(alpha=best_alpha).fit(Xtr, Ytr).predict(Xte), best_alpha


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    reps = args.reps or REPRESENTATIONS

    # ---------------- load ----------------
    consensus = pd.read_parquet(args.consensus)
    feature_cols = [c for c in consensus.columns if not c.startswith("Metadata_")]
    consensus = consensus.set_index("Metadata_JCP2022")
    print(f"consensus: {len(consensus):,} constructs x {len(feature_cols)} features")

    splits = pd.read_csv(args.splits).set_index("Metadata_JCP2022")
    print(f"splits:    {len(splits):,} constructs")

    gates = {"all": None}
    if args.activity and args.activity.exists():
        act = pd.read_csv(args.activity).set_index("Metadata_JCP2022")
        active_ids = set(act.index[act["is_active"].astype(bool)])
        gates["active"] = active_ids
        print(f"activity:  {len(active_ids):,} active constructs")
    gate_names = (
        ["active", "all"] if args.gate == "both" and "active" in gates else
        [args.gate] if args.gate in gates else ["all"]
    )

    rows: list[dict] = []
    rank_rows: list[pd.DataFrame] = []   # per-construct ranks, for the class analysis (A3)

    for rep in reps:
        path = args.representations / f"{rep}.npz"
        if not path.exists():
            print(f"  [skip] {rep}: {path} not found")
            continue
        z = np.load(path, allow_pickle=True)
        rep_ids, Xall = [str(i) for i in z["ids"]], z["X"]
        rep_df = pd.DataFrame(Xall, index=rep_ids)
        print(f"\n=== {rep}  ({Xall.shape[1]}-d) ===")

        for gate in gate_names:
            keep = set(consensus.index) & set(rep_df.index) & set(splits.index)
            if gates.get(gate):
                keep &= gates[gate]
            ids = sorted(keep)
            if len(ids) < 100:
                print(f"  [skip] gate={gate}: only {len(ids)} constructs")
                continue

            X = rep_df.loc[ids].to_numpy(dtype=np.float64)
            Y = consensus.loc[ids, feature_cols].to_numpy(dtype=np.float64)
            S = splits.loc[ids]

            for regime, col in (("random", "random_fold"), ("homology", "homology_fold")):
                folds = sorted(S[col].unique())
                for f in folds:
                    te = (S[col] == f).to_numpy()
                    tr = ~te
                    if te.sum() < 50 or tr.sum() < 100:
                        continue

                    sc = StandardScaler().fit(X[tr])
                    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
                    Ytr, Yte = Y[tr], Y[te]
                    train_mean = Ytr.mean(axis=0)

                    pred, alpha = fit_ridge(Xtr, Ytr, Xte, ALPHA_GRID, rng)

                    rec = {"representation": rep, "gate": gate, "regime": regime,
                           "fold": int(f), "model": "ridge", "alpha": alpha,
                           "n_train": int(tr.sum()), "dim": int(X.shape[1])}
                    rec.update(retrieval_metrics(pred, Yte))
                    rec.update(r2_metrics(pred, Yte, train_mean))
                    rows.append(rec)

                    # per-construct ranks for A3 (class analysis). Recorded for the
                    # fitted model and, below, for its shuffled control on the same split.
                    te_ids = [ids[i] for i in np.flatnonzero(te)]
                    rk = per_construct_ranks(pred, Yte)
                    rank_rows.append(pd.DataFrame({
                        "Metadata_JCP2022": te_ids, "representation": rep, "gate": gate,
                        "regime": regime, "fold": int(f), "arm": "model",
                        "rank": rk, "n_test": int(te.sum()),
                        "rank_pct": rk / int(te.sum()),
                    }))

                    # --- controls, computed on the identical split ---
                    # global-mean predictor: the floor
                    mean_pred = np.repeat(train_mean[None, :], te.sum(), axis=0)
                    rec_m = {"representation": "global_mean", "gate": gate, "regime": regime,
                             "fold": int(f), "model": "baseline", "alpha": np.nan,
                             "n_train": int(tr.sum()), "dim": 0}
                    rec_m.update(retrieval_metrics(mean_pred, Yte))
                    rec_m.update(r2_metrics(mean_pred, Yte, train_mean))
                    rows.append(rec_m)

                    # shuffled-label control: same model, destroyed signal
                    perm = rng.permutation(int(tr.sum()))
                    pred_s, alpha_s = fit_ridge(Xtr, Ytr[perm], Xte, ALPHA_GRID, rng)
                    rec_s = {"representation": f"{rep}__shuffled", "gate": gate,
                             "regime": regime, "fold": int(f), "model": "ridge",
                             "alpha": alpha_s, "n_train": int(tr.sum()), "dim": int(X.shape[1])}
                    rec_s.update(retrieval_metrics(pred_s, Yte))
                    rec_s.update(r2_metrics(pred_s, Yte, train_mean))
                    rows.append(rec_s)

                    rk_s = per_construct_ranks(pred_s, Yte)
                    rank_rows.append(pd.DataFrame({
                        "Metadata_JCP2022": te_ids, "representation": rep, "gate": gate,
                        "regime": regime, "fold": int(f), "arm": "shuffled",
                        "rank": rk_s, "n_test": int(te.sum()),
                        "rank_pct": rk_s / int(te.sum()),
                    }))

                sub = [r for r in rows if r["representation"] == rep
                       and r["gate"] == gate and r["regime"] == regime]
                if sub:
                    t1 = np.mean([r["top1"] for r in sub])
                    t10 = np.mean([r["top10"] for r in sub])
                    ch = np.mean([r["top1_chance"] for r in sub])
                    print(f"  gate={gate:6} {regime:9}  top1={t1:.4f} "
                          f"({t1 / ch:5.1f}x chance)  top10={t10:.4f}")

    # ---------------- write ----------------
    res = pd.DataFrame(rows)
    res.to_csv(args.outdir / "results.csv", index=False)

    if rank_rows:
        rk = pd.concat(rank_rows, ignore_index=True)
        rk.to_csv(args.outdir / "per_construct_ranks.csv.gz", index=False,
                  compression="gzip")
        print(f"per-construct ranks: {len(rk):,} rows -> per_construct_ranks.csv.gz")

    agg = (res.groupby(["representation", "gate", "regime"])
              .agg(**{c: (c, "mean") for c in
                       ["top1", "top10", "mrr", "rank_pct", "cosine_self",
                        "top1_chance", "top10_chance", "mrr_chance",
                        "r2_mean", "r2_median", "r2_frac_positive", "n_test"]},
                   top1_sd=("top1", "std"), n_folds=("fold", "count"))
              .reset_index())
    agg["top1_over_chance"] = agg["top1"] / agg["top1_chance"]
    agg["top10_over_chance"] = agg["top10"] / agg["top10_chance"]
    agg.to_csv(args.outdir / "summary.csv", index=False)

    (args.outdir / "benchmark_log.json").write_text(json.dumps(
        {"reps": reps, "alpha_grid": ALPHA_GRID, "seed": args.seed,
         "n_features_target": len(feature_cols)}, indent=2))

    print(f"\nWrote {len(res):,} rows -> {args.outdir}")


if __name__ == "__main__":
    main()

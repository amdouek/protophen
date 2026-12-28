#!/usr/bin/env python
"""
Stage 27 (Addendum F1/F2): which aspects of morphology are sequence-predictable?

Stage 6 fitted ESM-2 to a 722-dimensional post-Harmony profile whose axes have
no names, so it could say how much is predictable but not what. This fits the
same representation to the *named* pre-correction profile, restricted to one
feature family at a time, and asks where the signal lives.

Endpoint is the rank-percentile advantage, 0.5 - rank_pct, whose expectation is
0 under chance at any dimensionality and is therefore comparable across families
of different size.

Arms (pre-registered in DEVIATIONS.md, Addendum F1):
    z         per-feature z-scored on the training fold. PRIMARY for
              cross-family comparison -- without it cosine retrieval is
              dominated by whichever family carries the largest-scale features.
    raw       un-z-scored; the arm methodologically comparable to stage 6.
    resid_z   library-batch mean removed (estimated on TRAINING constructs
              only), then z-scored. DECISIVE: 11.2% of multi-member sequence
              clusters sit entirely within one library batch against 1.4%
              expected by chance, so batch is a live alternative explanation
              for any family effect.

Controls:
    shuffled          training labels permuted, identical split
    batch_mean        predict from the construct's library-batch mean, using
                      no sequence at all -- the floor batch alone buys
    size-matched null 50 random feature draws of the same size per family,
                      the analogue of finding 6's equal-size random removal

Fitting note: ridge is solved from the eigendecomposition of X'X, so every
alpha, every family and every null draw is a slice-and-matmul on quantities
computed once per fold. Alpha for a null draw is inherited from its matched
real family -- the null asks about the feature subset, not the regularisation,
and holding alpha fixed is the tighter comparison.

Outputs (to --outdir):
    family_results.csv   one row per (arm, partition, family, fold)
    null_results.csv     one row per (arm, size, draw, fold)
    controls.csv         batch_mean and full-profile reference rows
    stratify_log.json

Run:
    python scripts/27_feature_stratify.py \
        --consensus studies/orf_feasibility/results/stages/consensus_featselect.parquet \
        --feature-map studies/orf_feasibility/results/stages/feature_map.csv \
        --well-map studies/orf_feasibility/results/stages/well_plate_map.csv \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --representation studies/orf_feasibility/results/representations/esm2_meanvar.npz \
        --outdir studies/orf_feasibility/results/stratify
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
MIN_FAMILY = 10          # pre-registered: smaller groups pool into `other`
N_NULL = 50              # pre-registered: 50 size-matched draws
PARTITIONS = ["compartment", "measurement", "channel"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--feature-map", required=True, type=Path)
    p.add_argument("--well-map", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--representation", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--arms", nargs="*", default=["z", "raw", "resid_z"])
    p.add_argument("--n-null", type=int, default=N_NULL)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def retrieval(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Rank each construct's true profile against all others by cosine."""
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T
    n = sim.shape[0]
    diag = np.diag(sim)[:, None]
    ranks = (sim > diag).sum(axis=1) + 1
    rank_pct = float(np.mean(ranks / n))
    return {
        "n_test": int(n),
        "top1": float((ranks == 1).mean()),
        "top10": float((ranks <= 10).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "rank_pct": rank_pct,
        "advantage": 0.5 - rank_pct,          # the pre-registered endpoint
        "top1_over_chance": float((ranks == 1).mean() * n),
    }


class FoldSolver:
    """Ridge from the eigendecomposition of X'X, reusable across families.

    pred_te(alpha, S) = (Xte V) diag(1/(s + alpha)) (V' X' Ytr)[:, S]

    so the only per-family work is a column slice and two small matmuls.
    """

    def __init__(self, Xtr: np.ndarray, Xte: np.ndarray):
        # standardise on train, as stage 6 does
        mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-12)
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        self.Xtr = Xtr
        gram = Xtr.T @ Xtr
        s, V = np.linalg.eigh(gram)
        self.s = np.clip(s, 0, None)
        self.V = V
        self.A = Xte @ V                      # n_te x r
        self.VtXt = V.T @ Xtr.T               # r x n_tr

    def targets(self, Ytr: np.ndarray) -> np.ndarray:
        """M = V' X' Ytr, computed once per Y-arm."""
        return self.VtXt @ Ytr                # r x k_all

    def predict(self, M: np.ndarray, alpha: float, cols: np.ndarray) -> np.ndarray:
        return (self.A * (1.0 / (self.s + alpha))) @ M[:, cols]


def choose_alpha(inner, Ytr_arm, cols, tr_idx) -> float:
    """3-fold inner CV on the training fold, scored by R^2 on the family subset."""
    best_a, best_s = ALPHA_GRID[0], -np.inf
    for a in ALPHA_GRID:
        scores = []
        for soln, va_local, Minner in inner:
            pv = soln.predict(Minner, a, cols)
            yv = Ytr_arm[va_local][:, cols]
            ss_res = ((yv - pv) ** 2).sum()
            ss_tot = ((yv - yv.mean(0)) ** 2).sum()
            scores.append(1.0 - ss_res / max(ss_tot, 1e-12))
        m = float(np.mean(scores))
        if m > best_s:
            best_a, best_s = a, m
    return best_a


def main() -> None:
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    log: dict[str, object] = {"n_null": a.n_null, "arms": a.arms, "seed": a.seed}

    # ---------------- load ----------------
    cons = pd.read_parquet(a.consensus)
    feats = [c for c in cons.columns if not c.startswith("Metadata_")]
    cons = cons.set_index("Metadata_JCP2022")

    fmap = pd.read_csv(a.feature_map).set_index("feature").loc[feats]
    splits = pd.read_csv(a.splits).set_index("Metadata_JCP2022")

    wm = pd.read_csv(a.well_map)
    batch = (wm.groupby("Metadata_JCP2022")["Metadata_Plate"]
               .apply(lambda s: "|".join(sorted(set(s)))))

    z = np.load(a.representation, allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])

    ids = sorted(set(cons.index) & set(rep.index) & set(splits.index) & set(batch.index))
    print(f"constructs: {len(ids):,}   features: {len(feats)}   rep dim: {rep.shape[1]}")
    log["n_constructs"] = len(ids)
    log["n_features"] = len(feats)

    X = rep.loc[ids].to_numpy(np.float64)
    Y0 = cons.loc[ids, feats].to_numpy(np.float64)
    S = splits.loc[ids, "homology_fold"].to_numpy()
    B = pd.Categorical(batch.loc[ids]).codes
    n_batches = int(B.max() + 1)
    log["n_batches"] = n_batches
    print(f"library batches: {n_batches}")

    # ---------------- families ----------------
    families: list[tuple[str, str, np.ndarray]] = []
    for part in PARTITIONS:
        vc = fmap[part].value_counts()
        small = set(vc[vc < MIN_FAMILY].index)
        lab = fmap[part].where(~fmap[part].isin(small), "other")
        for fam in sorted(lab.unique()):
            cols = np.flatnonzero((lab == fam).to_numpy())
            if len(cols) >= MIN_FAMILY:
                families.append((part, fam, cols))
    # supplementary, not pre-registered: all cross-channel correlation features
    pair_cols = np.flatnonzero(fmap["channel"].str.contains(r"\+", regex=True).to_numpy())
    if len(pair_cols) >= MIN_FAMILY:
        families.append(("channel_supp", "cross_channel_all", pair_cols))
    families.append(("all", "full_profile", np.arange(len(feats))))

    print(f"families: {len(families)}")
    for part, fam, cols in families:
        print(f"    {part:14} {fam:22} {len(cols):4d}")
    log["families"] = [{"partition": p, "family": f, "n": int(len(c))} for p, f, c in families]

    null_sizes = sorted({len(c) for p, f, c in families if p != "all"})
    log["null_sizes"] = null_sizes

    rows, null_rows, ctrl_rows = [], [], []
    t0 = time.time()

    for fold in sorted(np.unique(S)):
        te = S == fold
        tr = ~te
        print(f"\n=== fold {fold}  train {tr.sum():,}  test {te.sum():,} "
              f"({time.time()-t0:.0f}s) ===")

        solver = FoldSolver(X[tr], X[te])

        # inner CV structure, shared by every arm and family
        inner_assign = rng.integers(0, 3, size=int(tr.sum()))
        inner_solvers = []
        for k in range(3):
            itr, iva = inner_assign != k, inner_assign == k
            isol = FoldSolver(solver.Xtr[itr], solver.Xtr[iva])
            inner_solvers.append((isol, iva, itr))

        for arm in a.arms:
            Ytr_raw, Yte_raw = Y0[tr], Y0[te]

            if arm == "resid_z":
                # batch means from TRAINING constructs only, else this leaks
                bm = np.zeros((n_batches, Y0.shape[1]))
                gmean = Ytr_raw.mean(0)
                Btr = B[tr]
                for b in range(n_batches):
                    m = Btr == b
                    bm[b] = Ytr_raw[m].mean(0) if m.sum() >= 2 else gmean
                Ytr_a = Ytr_raw - bm[Btr]
                Yte_a = Yte_raw - bm[B[te]]
            else:
                Ytr_a, Yte_a = Ytr_raw.copy(), Yte_raw.copy()

            if arm in ("z", "resid_z"):
                mu, sd = Ytr_a.mean(0), Ytr_a.std(0).clip(min=1e-12)
                Ytr_a = (Ytr_a - mu) / sd
                Yte_a = (Yte_a - mu) / sd

            M = solver.targets(Ytr_a)
            inner = [(isol, iva, isol.targets(Ytr_a[itr]))
                     for isol, iva, itr in inner_solvers]

            # shuffled control shares the arm's preprocessing
            perm = rng.permutation(int(tr.sum()))
            M_shuf = solver.targets(Ytr_a[perm])

            alpha_by_size: dict[int, float] = {}

            for part, fam, cols in families:
                alpha = choose_alpha(inner, Ytr_a, cols, tr)
                alpha_by_size.setdefault(len(cols), alpha)

                pred = solver.predict(M, alpha, cols)
                rec = {"arm": arm, "partition": part, "family": fam,
                       "n_features": len(cols), "fold": int(fold),
                       "alpha": alpha, "control": "model"}
                rec.update(retrieval(pred, Yte_a[:, cols]))
                rows.append(rec)

                pred_s = solver.predict(M_shuf, alpha, cols)
                rec_s = {"arm": arm, "partition": part, "family": fam,
                         "n_features": len(cols), "fold": int(fold),
                         "alpha": alpha, "control": "shuffled"}
                rec_s.update(retrieval(pred_s, Yte_a[:, cols]))
                rows.append(rec_s)

            # ---- batch-mean predictor: no sequence at all ----
            bm2 = np.zeros((n_batches, Y0.shape[1]))
            gm2 = Ytr_a.mean(0)
            Btr = B[tr]
            for b in range(n_batches):
                m = Btr == b
                bm2[b] = Ytr_a[m].mean(0) if m.sum() >= 2 else gm2
            pred_b = bm2[B[te]]
            rec_b = {"arm": arm, "partition": "control", "family": "batch_mean",
                     "n_features": len(feats), "fold": int(fold),
                     "alpha": np.nan, "control": "batch_mean"}
            rec_b.update(retrieval(pred_b, Yte_a))
            ctrl_rows.append(rec_b)

            # ---- size-matched nulls ----
            for k in null_sizes:
                alpha = alpha_by_size.get(k, 1e3)
                for d in range(a.n_null):
                    cols_r = rng.choice(len(feats), size=k, replace=False)
                    pr = solver.predict(M, alpha, cols_r)
                    r = {"arm": arm, "size": int(k), "draw": int(d),
                         "fold": int(fold), "alpha": alpha}
                    r.update(retrieval(pr, Yte_a[:, cols_r]))
                    null_rows.append(r)

            adv = np.mean([r["advantage"] for r in rows
                           if r["arm"] == arm and r["fold"] == fold
                           and r["family"] == "full_profile" and r["control"] == "model"])
            print(f"  arm={arm:8} full-profile advantage {adv:+.4f}   "
                  f"batch_mean {rec_b['advantage']:+.4f}")

    pd.DataFrame(rows).to_csv(a.outdir / "family_results.csv", index=False)
    pd.DataFrame(null_rows).to_csv(a.outdir / "null_results.csv", index=False)
    pd.DataFrame(ctrl_rows).to_csv(a.outdir / "controls.csv", index=False)
    log["runtime_seconds"] = round(time.time() - t0, 1)
    (a.outdir / "stratify_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nWrote {len(rows):,} family rows, {len(null_rows):,} null rows "
          f"-> {a.outdir}  ({log['runtime_seconds']}s)")


if __name__ == "__main__":
    main()

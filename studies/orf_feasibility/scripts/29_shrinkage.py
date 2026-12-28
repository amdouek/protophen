#!/usr/bin/env python
"""
Stage 29 (Addendum F3): does per-construct noise weighting beat the median?

PING shrinks each perturbation's profile toward the global mean by
`tau^2 / (tau^2 + s^2)`. The lever that makes that interesting there is
VARIABLE replicate depth. F0 established there is none here: 99.5% of
constructs have exactly 5 replicate wells, CV 0.064. So a pooled-variance
shrinkage factor would be a constant per feature -- a global diagonal
reweighting of an already-sphered profile, which must not be reported as
empirical-Bayes shrinkage.

What remains testable is the per-construct form: a weight that varies by
construct because each construct's own replicate scatter varies. With n = 5
that is 4 df and a 71% relative SE on the variance, so the variances are
themselves stabilised toward the per-feature pooled variance before use.

Two evaluation modes, because the choice is not neutral:

    fixed_target  (PRIMARY) train on shrunk profiles, evaluate retrieval
                  against the ORIGINAL median test profiles. Holds the
                  evaluation fixed, so this isolates whether shrinkage gives
                  a better training signal.
    shrunk_target train AND evaluate in the shrunk space. Partly tautological
                  -- shrinkage pulls test profiles together and so changes the
                  geometry being retrieved in. Reported, not primary.

Arms:
    median              stage-6 baseline
    mean                plain mean over replicates
    shrunk_constant     pooled per-feature variance only; the degenerate
                        Wiener filter F0 warns about
    shrunk_perconstruct per-construct, per-feature weights

If shrunk_perconstruct does not beat shrunk_constant, the per-construct
machinery is doing nothing and is reported as doing nothing.

Outputs (to --outdir):
    shrinkage_results.csv
    weight_summary.csv      distribution of the shrinkage weights actually used
    shrinkage_log.json

Run:
    python scripts/29_shrinkage.py \
        --wells studies/orf_feasibility/results/dataset/wells_filtered.parquet \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --representation studies/orf_feasibility/results/representations/esm2_meanvar.npz \
        --outdir studies/orf_feasibility/results/shrinkage
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
PRIOR_DF = [0.0, 4.0, 20.0]       # variance stabilisation; 4.0 is primary
PRIMARY_D0 = 4.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wells", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--representation", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def retrieval(pred, true):
    p = pred / np.linalg.norm(pred, axis=1, keepdims=True).clip(min=1e-12)
    t = true / np.linalg.norm(true, axis=1, keepdims=True).clip(min=1e-12)
    sim = p @ t.T
    n = sim.shape[0]
    ranks = (sim > np.diag(sim)[:, None]).sum(axis=1) + 1
    return {"n_test": int(n), "top1": float((ranks == 1).mean()),
            "top10": float((ranks <= 10).mean()), "mrr": float((1.0 / ranks).mean()),
            "rank_pct": float(np.mean(ranks / n)),
            "advantage": 0.5 - float(np.mean(ranks / n)),
            "top1_over_chance": float((ranks == 1).mean() * n)}


class FoldSolver:
    def __init__(self, Xtr, Xte):
        mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-12)
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        self.Xtr = Xtr
        s, V = np.linalg.eigh(Xtr.T @ Xtr)
        self.s, self.V = np.clip(s, 0, None), V
        self.A = Xte @ V
        self.VtXt = V.T @ Xtr.T

    def targets(self, Ytr):
        return self.VtXt @ Ytr

    def predict(self, M, alpha):
        return (self.A * (1.0 / (self.s + alpha))) @ M


def main() -> None:
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    log: dict[str, object] = {}
    t0 = time.time()

    print("loading well-level profiles ...")
    w = pd.read_parquet(a.wells)
    feats = [c for c in w.columns if not c.startswith("Metadata_")]
    g = w.groupby("Metadata_JCP2022", observed=True)

    ids_all = sorted(w["Metadata_JCP2022"].unique())
    med = g[feats].median()
    mean = g[feats].mean()
    var = g[feats].var(ddof=1)            # within-construct, across replicates
    nrep = g.size()
    print(f"  {len(ids_all):,} constructs x {len(feats)} features, "
          f"median {nrep.median():.0f} wells")

    splits = pd.read_csv(a.splits).set_index("Metadata_JCP2022")
    z = np.load(a.representation, allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    ids = sorted(set(med.index) & set(rep.index) & set(splits.index))
    print(f"  common constructs: {len(ids):,}")
    log["n_constructs"] = len(ids)

    X = rep.loc[ids].to_numpy(np.float64)
    MED = med.loc[ids, feats].to_numpy(np.float64)
    MEAN = mean.loc[ids, feats].to_numpy(np.float64)
    VAR = var.loc[ids, feats].to_numpy(np.float64)
    N = nrep.loc[ids].to_numpy(np.float64)[:, None]
    S = splits.loc[ids, "homology_fold"].to_numpy()

    rows, wrows = [], []

    for fold in sorted(np.unique(S)):
        te, tr = S == fold, ~(S == fold)
        print(f"\n=== fold {fold}  train {tr.sum():,}  test {te.sum():,} "
              f"({time.time()-t0:.0f}s) ===")
        solver = FoldSolver(X[tr], X[te])
        inner_assign = rng.integers(0, 3, size=int(tr.sum()))
        inner_struct = []
        for k in range(3):
            itr, iva = inner_assign != k, inner_assign == k
            inner_struct.append((FoldSolver(solver.Xtr[itr], solver.Xtr[iva]), iva, itr))

        # --- all estimated on TRAINING constructs only ---
        gmean = MEAN[tr].mean(0)                       # global feature mean
        tau2 = MEAN[tr].var(0, ddof=1)                 # between-construct variance
        pooled = np.nanmean(VAR[tr], axis=0)           # pooled within-construct variance

        for d0 in PRIOR_DF:
            d = N - 1.0
            v_stab = (d0 * pooled[None, :] + d * VAR) / (d0 + d)
            se2_pc = v_stab / N                        # per-construct SE^2 of the mean
            se2_const = (pooled / N.mean())[None, :]   # pooled; constant per feature

            w_pc = tau2[None, :] / (tau2[None, :] + se2_pc)
            w_const = tau2[None, :] / (tau2[None, :] + se2_const)

            if d0 == PRIMARY_D0:
                wrows.append({"fold": int(fold), "d0": d0,
                              "w_pc_mean": float(np.nanmean(w_pc)),
                              "w_pc_sd": float(np.nanstd(w_pc)),
                              "w_pc_p05": float(np.nanpercentile(w_pc, 5)),
                              "w_pc_p95": float(np.nanpercentile(w_pc, 95)),
                              "w_const_mean": float(np.nanmean(w_const)),
                              "w_const_sd": float(np.nanstd(w_const)),
                              "sd_across_constructs_mean":
                                  float(np.nanmean(np.nanstd(w_pc, axis=0)))})

            targets = {
                "median": MED,
                "mean": MEAN,
                "shrunk_constant": gmean + w_const * (MEAN - gmean),
                "shrunk_perconstruct": gmean + w_pc * (MEAN - gmean),
            }
            if d0 != PRIMARY_D0:
                targets = {k: v for k, v in targets.items()
                           if k == "shrunk_perconstruct"}

            for arm, Yall in targets.items():
                Yall = np.nan_to_num(Yall, nan=0.0)
                Ytr = Yall[tr]
                M = solver.targets(Ytr)
                Min = [(iso, iva, iso.targets(Ytr[itr]))
                       for iso, iva, itr in inner_struct]
                best_a, best_s = ALPHA_GRID[0], -np.inf
                for al in ALPHA_GRID:
                    sc = []
                    for iso, iva, Mi in Min:
                        pv, yv = iso.predict(Mi, al), Ytr[iva]
                        sc.append(1 - ((yv - pv) ** 2).sum() /
                                  max(((yv - yv.mean(0)) ** 2).sum(), 1e-12))
                    if np.mean(sc) > best_s:
                        best_a, best_s = al, float(np.mean(sc))

                pred = solver.predict(M, best_a)
                for mode, Yte_eval in (("fixed_target", MED[te]),
                                       ("shrunk_target", Yall[te])):
                    rec = {"arm": arm, "d0": d0, "eval_mode": mode,
                           "control": "model", "fold": int(fold), "alpha": best_a}
                    rec.update(retrieval(pred, Yte_eval))
                    rows.append(rec)

                perm = rng.permutation(int(tr.sum()))
                pred_s = solver.predict(solver.targets(Ytr[perm]), best_a)
                rec_s = {"arm": arm, "d0": d0, "eval_mode": "fixed_target",
                         "control": "shuffled", "fold": int(fold), "alpha": best_a}
                rec_s.update(retrieval(pred_s, MED[te]))
                rows.append(rec_s)

                if d0 == PRIMARY_D0:
                    adv = [r for r in rows if r["arm"] == arm and r["fold"] == fold
                           and r["eval_mode"] == "fixed_target"
                           and r["control"] == "model" and r["d0"] == d0][0]["advantage"]
                    print(f"  {arm:20} advantage {adv:+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(a.outdir / "shrinkage_results.csv", index=False)
    pd.DataFrame(wrows).to_csv(a.outdir / "weight_summary.csv", index=False)
    log["runtime_seconds"] = round(time.time() - t0, 1)
    (a.outdir / "shrinkage_log.json").write_text(json.dumps(log, indent=2))

    print("\n=== fixed_target, d0=4 (primary) ===")
    sub = df[(df.eval_mode == "fixed_target") & (df.control == "model") &
             (df.d0 == PRIMARY_D0)]
    print(sub.groupby("arm")["advantage"].agg(["mean", "std"]).to_string())
    print(f"\nWrote -> {a.outdir}")


if __name__ == "__main__":
    main()

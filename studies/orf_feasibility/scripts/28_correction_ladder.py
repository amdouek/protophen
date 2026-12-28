#!/usr/bin/env python
"""
Stage 28 (Addendum F2): does batch correction create or destroy the signal?

The JUMP ORF arm publishes the same measurements at three rungs of correction.
Stage 6 used only the last. This runs the identical retrieval benchmark on all
three, with identical constructs, homology folds and representation, so the
only thing that varies is the correction.

    featselect  named CellProfiler features, not batch corrected
    sphering    ZCA-whitened
    harmony     batch-integrated; what stage 6 used

Pre-registered reading 3 matters most and is pre-committed: if the UNcorrected
profile scores higher, that is not an improvement to report. It would mean the
uncorrected profile holds predictable structure that correction removes, and
the batch arms decide whether that structure is biology or batch.

Outputs (to --outdir):
    ladder_results.csv   one row per (stage, arm, control, fold)
    ladder_log.json

Run:
    python scripts/28_correction_ladder.py \
        --stage featselect=studies/orf_feasibility/results/stages/consensus_featselect.parquet \
        --stage sphering=studies/orf_feasibility/results/stages/consensus_sphering.parquet \
        --stage harmony=studies/orf_feasibility/results/dataset/consensus.parquet \
        --well-map studies/orf_feasibility/results/stages/well_plate_map.csv \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --representation studies/orf_feasibility/results/representations/esm2_meanvar.npz \
        --outdir studies/orf_feasibility/results/ladder
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", action="append", required=True,
                   help="name=path; repeatable, evaluated in the order given")
    p.add_argument("--well-map", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--representation", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def retrieval(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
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

    stages = {}
    for spec in a.stage:
        name, _, path = spec.partition("=")
        stages[name] = Path(path)

    splits = pd.read_csv(a.splits).set_index("Metadata_JCP2022")
    wm = pd.read_csv(a.well_map)
    batch = (wm.groupby("Metadata_JCP2022")["Metadata_Plate"]
               .apply(lambda s: "|".join(sorted(set(s)))))
    z = np.load(a.representation, allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])

    frames = {}
    for name, path in stages.items():
        c = pd.read_parquet(path)
        fcols = [x for x in c.columns if not x.startswith("Metadata_")]
        frames[name] = (c.set_index("Metadata_JCP2022"), fcols)
        print(f"{name:12} {len(c):,} constructs x {len(fcols)} features  <- {path.name}")

    ids = sorted(set.intersection(
        *[set(f.index) for f, _ in frames.values()],
        set(rep.index), set(splits.index), set(batch.index)))
    print(f"\ncommon constructs: {len(ids):,}")

    X = rep.loc[ids].to_numpy(np.float64)
    S = splits.loc[ids, "homology_fold"].to_numpy()
    B = pd.Categorical(batch.loc[ids]).codes
    nb = int(B.max() + 1)

    rows = []
    t0 = time.time()
    for fold in sorted(np.unique(S)):
        te, tr = S == fold, ~(S == fold)
        solver = FoldSolver(X[tr], X[te])
        inner_assign = rng.integers(0, 3, size=int(tr.sum()))
        inner = []
        for k in range(3):
            itr, iva = inner_assign != k, inner_assign == k
            inner.append((FoldSolver(solver.Xtr[itr], solver.Xtr[iva]), iva, itr))
        print(f"\n=== fold {fold} ({time.time()-t0:.0f}s) ===")

        for name, (cdf, fcols) in frames.items():
            Yall = cdf.loc[ids, fcols].to_numpy(np.float64)
            for arm in ("raw", "z", "resid_z"):
                Ytr, Yte = Yall[tr].copy(), Yall[te].copy()
                if arm == "resid_z":
                    # library-batch mean removed, estimated on TRAINING
                    # constructs only. This is the decisive arm: the
                    # batch_mean control reaches +0.10..+0.15 on the sphered
                    # profile, so batch is a live alternative explanation for
                    # the frozen headline itself, not only for F1's families.
                    bmr = np.zeros((nb, Ytr.shape[1]))
                    gmr, Btr0 = Ytr.mean(0), B[tr]
                    for b in range(nb):
                        mk = Btr0 == b
                        bmr[b] = Ytr[mk].mean(0) if mk.sum() >= 2 else gmr
                    Ytr = Ytr - bmr[Btr0]
                    Yte = Yte - bmr[B[te]]
                if arm in ("z", "resid_z"):
                    mu, sd = Ytr.mean(0), Ytr.std(0).clip(min=1e-12)
                    Ytr, Yte = (Ytr - mu) / sd, (Yte - mu) / sd

                M = solver.targets(Ytr)
                Min = [(iso, iva, iso.targets(Ytr[itr])) for iso, iva, itr in inner]
                best_a, best_s = ALPHA_GRID[0], -np.inf
                for al in ALPHA_GRID:
                    sc = []
                    for iso, iva, Mi in Min:
                        pv = iso.predict(Mi, al)
                        yv = Ytr[iva]
                        sc.append(1 - ((yv - pv) ** 2).sum() /
                                  max(((yv - yv.mean(0)) ** 2).sum(), 1e-12))
                    if np.mean(sc) > best_s:
                        best_a, best_s = al, float(np.mean(sc))

                rec = {"stage": name, "arm": arm, "control": "model",
                       "fold": int(fold), "alpha": best_a, "dim": len(fcols)}
                rec.update(retrieval(solver.predict(M, best_a), Yte))
                rows.append(rec)

                perm = rng.permutation(int(tr.sum()))
                rec_s = {"stage": name, "arm": arm, "control": "shuffled",
                         "fold": int(fold), "alpha": best_a, "dim": len(fcols)}
                rec_s.update(retrieval(solver.predict(solver.targets(Ytr[perm]), best_a), Yte))
                rows.append(rec_s)

                bm = np.zeros((nb, Ytr.shape[1]))
                gm, Btr = Ytr.mean(0), B[tr]
                for b in range(nb):
                    m = Btr == b
                    bm[b] = Ytr[m].mean(0) if m.sum() >= 2 else gm
                rec_b = {"stage": name, "arm": arm, "control": "batch_mean",
                         "fold": int(fold), "alpha": np.nan, "dim": len(fcols)}
                rec_b.update(retrieval(bm[B[te]], Yte))
                rows.append(rec_b)

                print(f"  {name:12} {arm:4} advantage {rec['advantage']:+.4f}  "
                      f"shuffled {rec_s['advantage']:+.4f}  batch {rec_b['advantage']:+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(a.outdir / "ladder_results.csv", index=False)
    (a.outdir / "ladder_log.json").write_text(json.dumps(
        {"stages": {k: str(v) for k, v in stages.items()},
         "n_constructs": len(ids), "seed": a.seed,
         "runtime_seconds": round(time.time() - t0, 1)}, indent=2))

    print("\n=== mean advantage over folds ===")
    piv = (df[df.control == "model"].groupby(["stage", "arm"])["advantage"]
             .agg(["mean", "std"]).reset_index())
    print(piv.to_string(index=False))
    print(f"\nWrote -> {a.outdir}")


if __name__ == "__main__":
    main()

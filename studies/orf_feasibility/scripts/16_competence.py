#!/usr/bin/env python
"""
Stage 16: can we estimate competence on an unseen protein at all? (A/C2)

"Competence" = for a protein the model has not seen, how well will the model
rank its morphological profile? Five instruments compete to predict it, scored
head to head on held-out ORF constructs where the answer is known.

The point of this script is that the *binning approach can lose*. The B-note
concluded binning was the right instrument and distance was not, but that
conclusion came from B1 and B2 describing ORF data, never from testing either
as a predictor. C2 fixed the test, the scoring and the readings in advance.

Instruments
    constant     global mean competence -- the floor every instrument must beat
    length       from log sequence length
    nn_distance  cosine distance to the nearest training neighbour (the B2 idea)
    class        from functional class membership (the C1 idea)
    combined     all features, one ridge model

Regimes
    (a) class_present  standard homology-disjoint split
    (b) class_absent   leave-one-class-out predictions from B1 -- the regime a
                       de novo design is actually in, and the one that decides

Every instrument is fit on folds != k and scored on fold k, so none of them sees
the constructs it is judged on. Scoring is Spearman rho (primary) and mean
absolute error (calibration), paired across instruments on identical splits.

**No instrument is carried forward to de novo designs unless it beats
`constant` on regime (b).**

Outputs (to --outdir): competence_benchmark.csv, competence_log.json

Run:
    python scripts/16_competence.py \
        --generalisation studies/orf_feasibility/results/generalisation \
        --representations studies/orf_feasibility/results/representations \
        --annotations studies/orf_feasibility/results/annotation/annotations.csv \
        --sequences studies/orf_feasibility/results/dataset/sequences.csv \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --outdir studies/orf_feasibility/results/competence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
INSTRUMENTS = ["constant", "length", "nn_distance", "class", "combined"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generalisation", required=True, type=Path)
    p.add_argument("--representations", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--sequences", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--rep", default="esm2_mean")
    return p.parse_args()


def features_for(df: pd.DataFrame, which: str) -> np.ndarray:
    if which == "constant":
        return np.zeros((len(df), 1))
    if which == "length":
        return df[["log_len"]].to_numpy(float)
    if which == "nn_distance":
        return df[["nn_distance"]].to_numpy(float)
    if which == "class":
        return df[CLASSES].to_numpy(float)
    if which == "combined":
        return np.column_stack([df[["log_len", "nn_distance"]].to_numpy(float),
                                df[CLASSES].to_numpy(float)])
    raise ValueError(which)


def run_regime(df: pd.DataFrame, name: str) -> list[dict]:
    """Fit each instrument on folds != k, score on fold k."""
    out = []
    folds = sorted(df["fold"].unique())
    for inst in INSTRUMENTS:
        rhos, maes = [], []
        for k in folds:
            te = (df["fold"] == k).to_numpy()
            tr = ~te
            if te.sum() < 50 or tr.sum() < 200:
                continue
            ytr, yte = df.loc[tr, "rank_pct"].to_numpy(), df.loc[te, "rank_pct"].to_numpy()
            if inst == "constant":
                pred = np.full(te.sum(), ytr.mean())
            else:
                Xtr, Xte = features_for(df[tr], inst), features_for(df[te], inst)
                m = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(Xtr, ytr)
                pred = m.predict(Xte)
            # a constant prediction has no rank information; rho is undefined,
            # recorded as 0 rather than nan so it scores as the floor it is
            rho = 0.0 if np.std(pred) < 1e-12 else float(stats.spearmanr(pred, yte)[0])
            rhos.append(rho)
            maes.append(float(np.mean(np.abs(pred - yte))))
        if rhos:
            out.append({"regime": name, "instrument": inst,
                        "n_obs": int(len(df)), "n_folds": len(rhos),
                        "spearman": float(np.mean(rhos)),
                        "spearman_sd": float(np.std(rhos)),
                        "mae": float(np.mean(maes)),
                        "_rhos": rhos, "_maes": maes})
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    ann = pd.read_csv(args.annotations).set_index("Metadata_JCP2022")
    ann = ann[ann["has_go"].astype(bool)]
    seqs = pd.read_csv(args.sequences).set_index("Metadata_JCP2022")
    seqs = seqs[seqs["sequence"].notna()]
    lengths = seqs["sequence"].str.len().rename("length")
    splits = pd.read_csv(args.splits).set_index("Metadata_JCP2022")

    z = np.load(args.representations / f"{args.rep}.npz", allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])

    # ---------------- regime (a): class present ----------------
    a = pd.read_csv(args.generalisation / "distance_per_construct.csv.gz")
    a = (a.set_index("Metadata_JCP2022")
           .join(ann[CLASSES], how="inner")
           .join(lengths, how="inner").reset_index())
    a["log_len"] = np.log10(a["length"].astype(float))
    print(f"regime (a) class_present : {len(a):,} observations")

    # ---------------- regime (b): class absent ----------------
    b = pd.read_csv(args.generalisation / "loco_per_construct.csv.gz")
    b = b[b["condition"] == "class_removed"].copy()
    b = (b.set_index("Metadata_JCP2022")
           .join(ann[CLASSES], how="inner")
           .join(lengths, how="inner").reset_index())
    b["log_len"] = np.log10(b["length"].astype(float))

    # nn_distance must be measured against the *class-removed* training set,
    # not the standard one, or the feature does not match the regime
    ids_all = rep.index
    Xn = rep.to_numpy(np.float32)
    Xn = Xn / np.linalg.norm(Xn, axis=1, keepdims=True).clip(min=1e-12)
    pos = {i: k for k, i in enumerate(ids_all)}
    fold_of = splits["homology_fold"]
    nn = np.full(len(b), np.nan)
    for (cls, f), g in b.groupby(["class", "fold"]):
        in_cls = set(ann.index[ann[cls].astype(bool)])
        tr_ids = [i for i in ids_all
                  if i in fold_of.index and fold_of[i] != f and i not in in_cls]
        tr = np.array([pos[i] for i in tr_ids])
        q = np.array([pos[i] for i in g["Metadata_JCP2022"] if i in pos])
        rows = g.index.to_numpy()[: len(q)]
        for s in range(0, len(q), 512):
            sim = Xn[q[s:s + 512]] @ Xn[tr].T
            nn[rows[s:s + 512]] = 1.0 - sim.max(axis=1)
    b["nn_distance"] = nn
    b = b[b["nn_distance"].notna()].reset_index(drop=True)
    print(f"regime (b) class_absent  : {len(b):,} observations "
          f"({b['Metadata_JCP2022'].nunique():,} distinct constructs)")

    rows = run_regime(a, "class_present") + run_regime(b, "class_absent")
    res = pd.DataFrame(rows)

    # paired tests against the constant floor, on the regime that decides
    base = next(r for r in rows if r["regime"] == "class_absent"
                and r["instrument"] == "constant")
    for r in rows:
        if r["regime"] != "class_absent" or r["instrument"] == "constant":
            r["p_vs_constant"] = np.nan
            continue
        r["p_vs_constant"] = float(stats.ttest_rel(r["_maes"], base["_maes"])[1])

    res = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                        for r in rows])
    res.to_csv(args.outdir / "competence_benchmark.csv", index=False)

    for regime in ("class_present", "class_absent"):
        sub = res[res.regime == regime].sort_values("spearman", ascending=False)
        print(f"\n=== {regime} ===")
        print(sub[["instrument", "spearman", "spearman_sd", "mae",
                   "p_vs_constant"]].to_string(index=False,
                                               float_format=lambda x: f"{x:.4f}"))

    dec = res[res.regime == "class_absent"].sort_values("spearman", ascending=False)
    win = dec.iloc[0]
    const_rho = float(dec[dec.instrument == "constant"].spearman.iloc[0])
    beats = dec[(dec.spearman > const_rho + 1e-9) & (dec.instrument != "constant")]
    verdict = ("no instrument beats the constant floor on the deciding regime; "
               "per C2 none is carried forward to de novo designs"
               if beats.empty else
               f"best instrument on class_absent: {win['instrument']} "
               f"(rho={win['spearman']:.4f})")
    print(f"\nVERDICT: {verdict}")

    (args.outdir / "competence_log.json").write_text(json.dumps({
        "instruments": INSTRUMENTS,
        "n_class_present": int(len(a)), "n_class_absent": int(len(b)),
        "verdict": verdict,
        "beats_constant": sorted(beats["instrument"].tolist()),
    }, indent=2))
    print(f"\n-> {args.outdir}")


if __name__ == "__main__":
    main()

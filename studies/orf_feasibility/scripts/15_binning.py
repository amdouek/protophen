#!/usr/bin/env python
"""
Stage 15: functional binning of de novo designs, validated where truth exists (A/C1).

De novo designs carry no GO annotation, so their functional class has to be
inferred. C1 fixed the rule that any such method is validated on ORF constructs
first, because a binning method that is wrong propagates its error into every
downstream estimate and does so invisibly.

Method implemented here: `knn_esm` -- k-nearest neighbours in ESM-2 space among
GO-annotated ORF constructs, class score = the share of neighbours carrying that
class. It needs no structures, and it operates in the same representation the
phenotype model uses, so a failure here is informative about that model rather
than about a separate structural pipeline.

Validation is on the existing homology-disjoint folds: neighbours are drawn only
from training constructs, so a held-out construct can never retrieve a close
homologue of itself. Reported threshold-free (ROC AUC, average precision) and at
a prevalence-matched threshold (precision, recall, F1), per class.

**This is the weaker of the two methods C1 named.** Foldseek against PDB /
AlphaFold DB is the one that should work when sequence identity is absent, which
is the de novo case exactly. It is not run here: it needs predicted structures
for 15,084 designs. If `knn_esm` validates poorly on ORF proteins it will not
validate better on designs, and that is the result to report rather than paper
over.

Outputs (to --outdir):
    binning_validation.csv   per-class ORF validation metrics
    denovo_class_scores.csv  per-design class scores (if --denovo given)
    binning_log.json

Run:
    python scripts/15_binning.py \
        --representations studies/orf_feasibility/results/representations \
        --annotations studies/orf_feasibility/results/annotation/annotations.csv \
        --splits studies/orf_feasibility/results/splits/splits.csv \
        --denovo studies/orf_feasibility/results/denovo/representations \
        --outdir studies/orf_feasibility/results/binning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
K = 25          # fixed in advance; not tuned against the validation metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--representations", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument("--splits", required=True, type=Path)
    p.add_argument("--denovo", type=Path, default=None)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--rep", default="esm2_mean")
    p.add_argument("--k", type=int, default=K)
    return p.parse_args()


def knn_scores(Q: np.ndarray, R: np.ndarray, labels: np.ndarray,
               k: int, chunk: int = 512) -> np.ndarray:
    """Share of each query's k nearest reference neighbours carrying each class."""
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True).clip(min=1e-12)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True).clip(min=1e-12)
    out = np.zeros((len(Q), labels.shape[1]), dtype=np.float32)
    for s in range(0, len(Q), chunk):
        sim = Qn[s:s + chunk] @ Rn.T
        idx = np.argpartition(-sim, kth=min(k, sim.shape[1] - 1), axis=1)[:, :k]
        out[s:s + chunk] = labels[idx].mean(axis=1)
    return out


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    z = np.load(args.representations / f"{args.rep}.npz", allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    ann = pd.read_csv(args.annotations).set_index("Metadata_JCP2022")
    ann = ann[ann["has_go"].astype(bool)]
    splits = pd.read_csv(args.splits).set_index("Metadata_JCP2022")

    ids = sorted(set(rep.index) & set(ann.index) & set(splits.index))
    X = rep.loc[ids].to_numpy(dtype=np.float32)
    Yc = ann.loc[ids, CLASSES].to_numpy(dtype=np.float32)
    fold = splits.loc[ids, "homology_fold"].to_numpy()
    print(f"ORF reference cohort: {len(ids):,} constructs, {len(CLASSES)} classes")

    # ---------------- validate on ORF, homology-disjoint ----------------
    pred = np.zeros_like(Yc)
    for f in sorted(set(fold)):
        te, tr = fold == f, fold != f
        pred[te] = knn_scores(X[te], X[tr], Yc[tr], args.k)

    rows = []
    for j, c in enumerate(CLASSES):
        y, s = Yc[:, j], pred[:, j]
        prev = float(y.mean())
        thr = float(np.quantile(s, 1 - prev))        # prevalence-matched
        p = (s >= thr).astype(int)
        tp = int(((p == 1) & (y == 1)).sum())
        prec = tp / max(int(p.sum()), 1)
        rec = tp / max(int(y.sum()), 1)
        rows.append({
            "class": c, "n_positive": int(y.sum()), "prevalence": round(prev, 4),
            "roc_auc": round(float(roc_auc_score(y, s)), 4),
            "avg_precision": round(float(average_precision_score(y, s)), 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "lift_over_chance": round(prec / max(prev, 1e-9), 2),
        })
    val = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    val.to_csv(args.outdir / "binning_validation.csv", index=False)
    print("\nC1 -- knn_esm class assignment, validated on held-out ORF constructs\n")
    print(val.to_string(index=False))
    print(f"\nmean ROC AUC {val.roc_auc.mean():.4f}   "
          f"mean precision lift over chance {val.lift_over_chance.mean():.2f}x")

    log = {"method": "knn_esm", "k": args.k, "rep": args.rep,
           "n_reference": len(ids),
           "mean_roc_auc": round(float(val.roc_auc.mean()), 4),
           "mean_lift": round(float(val.lift_over_chance.mean()), 2)}

    # ---------------- apply to de novo designs ----------------
    if args.denovo:
        zd = np.load(args.denovo / f"{args.rep}.npz", allow_pickle=True)
        dn_ids = [str(i) for i in zd["ids"]]
        Xd = zd["X"].astype(np.float32)
        sc = knn_scores(Xd, X, Yc, args.k)
        out = pd.DataFrame(sc, columns=CLASSES)
        out.insert(0, "id", dn_ids)
        out.insert(1, "cohort", [i.split("|")[0] for i in dn_ids])
        out["top_class"] = out[CLASSES].idxmax(axis=1)
        out["top_score"] = out[CLASSES].max(axis=1)
        out.to_csv(args.outdir / "denovo_class_scores.csv", index=False)

        print("\nde novo class assignment (share of designs by top class):\n")
        tab = (out.groupby(["cohort", "top_class"]).size()
                  .unstack(fill_value=0))
        tab = tab.div(tab.sum(axis=1), axis=0).round(3)
        print(tab.to_string())
        log["denovo"] = {"n": len(out),
                         "median_top_score": round(float(out.top_score.median()), 3)}
        print(f"\nmedian top-class score: {out.top_score.median():.3f} "
              f"(1.0 = all {args.k} neighbours share the class)")

    (args.outdir / "binning_log.json").write_text(json.dumps(log, indent=2))
    print(f"\n-> {args.outdir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Stage 23: structural binning via Foldseek 3Di, head-to-head against C1's
sequence k-NN on identical constructs and folds (Addendum E1).

C1 named structural comparison as the method that should work when sequence
identity is absent, and did not run it. This runs it.

Representation: ProstT5-predicted 3Di (E1-note (d)), one predictor for both the
ORF reference and the de novo designs, so there is no predictor-mismatch
confound to correct for. ProstT5 emits a 3Di *sequence*, not coordinates, so
TM-score is unavailable and neighbours are ranked by Foldseek bit score
instead of the TM-score E1 named. Recorded in E1-note (e).

Two voting rules are reported:
  bits        neighbours weighted by Foldseek bit score (E1's intent)
  unweighted  plain mean over the k neighbours -- identical aggregation to
              C1, so the only thing that changes is the similarity measure.
The unweighted rule is the one the paired comparison turns on.

Controls, all pre-specified in E1:
  - shuffled class labels, expecting ROC AUC 0.5
  - argmax concentration on held-out ORF, because argmax over unbalanced
    multilabel is concentrated even on natural proteins (C1 recorded an
    error made by omitting this)

Usage:
  23_structural_binning.py <study_root> [--k 25] [--skip-search]
"""
from __future__ import annotations

import argparse
import os, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
K = 25
FMT = "query,target,fident,alnlen,evalue,bits"


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def foldseek_search(qdb, tdb, out_tsv, tmp, max_seqs=1000):
    run(["foldseek", "search", qdb, tdb, str(out_tsv) + ".db", tmp,
         "-a", "--max-seqs", max_seqs, "-e", "1000", "--threads", "10"])
    run(["foldseek", "convertalis", qdb, tdb, str(out_tsv) + ".db", out_tsv,
         "--format-output", FMT, "--threads", "10"])


def neighbour_scores(hits, query_ids, ref_ids, labels, k, weighted):
    """Class score per query from its k best reference hits."""
    ref_pos = {rid: i for i, rid in enumerate(ref_ids)}
    out = np.zeros((len(query_ids), labels.shape[1]), dtype=np.float32)
    n_nb = np.zeros(len(query_ids), dtype=int)
    by_q = dict(list(hits.groupby("query", sort=False)))
    for i, q in enumerate(query_ids):
        h = by_q.get(q)
        if h is None or h.empty:
            continue
        h = h[h.target != q]
        h = h[h.target.isin(ref_pos)]
        if h.empty:
            continue
        h = h.nlargest(k, "bits")
        idx = [ref_pos[t] for t in h.target]
        n_nb[i] = len(idx)
        L = labels[idx]
        if weighted:
            w = h.bits.to_numpy(dtype=np.float64)
            w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
            out[i] = (L * w[:, None]).sum(axis=0)
        else:
            out[i] = L.mean(axis=0)
    return out, n_nb


def knn_esm(Q, R, labels, k, chunk=512):
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True).clip(min=1e-12)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True).clip(min=1e-12)
    out = np.zeros((len(Q), labels.shape[1]), dtype=np.float32)
    for s in range(0, len(Q), chunk):
        sim = Qn[s:s + chunk] @ Rn.T
        idx = np.argpartition(-sim, kth=min(k, sim.shape[1] - 1), axis=1)[:, :k]
        out[s:s + chunk] = labels[idx].mean(axis=1)
    return out


def metrics(Y, P, tag):
    rows = []
    for j, c in enumerate(CLASSES):
        y, s = Y[:, j], P[:, j]
        if y.sum() == 0 or y.sum() == len(y):
            continue
        prev = float(y.mean())
        thr = float(np.quantile(s, 1 - prev))
        p = (s >= thr).astype(int)
        tp = int(((p == 1) & (y == 1)).sum())
        prec = tp / max(int(p.sum()), 1)
        rec = tp / max(int(y.sum()), 1)
        rows.append({"method": tag, "class": c, "n_positive": int(y.sum()),
                     "prevalence": round(prev, 4),
                     "roc_auc": round(float(roc_auc_score(y, s)), 4),
                     "avg_precision": round(float(average_precision_score(y, s)), 4),
                     "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                     "lift_over_chance": round(prec / max(prev, 1e-9), 2)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study_root")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--tmp", default=None,
                    help="foldseek scratch directory; defaults to "
                         "$TMPDIR/protophen_foldseek. It grows to several GB "
                         "and is safe to delete afterwards.")
    a = ap.parse_args()
    R = Path(a.study_root)
    S = R / "results/structures"
    out = R / "results/structural_binning"
    out.mkdir(parents=True, exist_ok=True)
    tmp = a.tmp or os.path.join(os.environ.get("TMPDIR", "/tmp"),
                                "protophen_foldseek")
    Path(tmp).mkdir(parents=True, exist_ok=True)

    orf_tsv = S / "orf_vs_orf.tsv"
    dn_tsv = S / "denovo_vs_orf.tsv"
    if not a.skip_search:
        if not orf_tsv.exists():
            foldseek_search(S / "prostt5/orfDB", S / "prostt5/orfDB", orf_tsv, tmp)
        if (S / "prostt5/denovoDB").exists() and not dn_tsv.exists():
            foldseek_search(S / "prostt5/denovoDB", S / "prostt5/orfDB", dn_tsv, tmp)

    cols = FMT.split(",")
    hits = pd.read_csv(orf_tsv, sep="\t", names=cols)
    hits["query"] = hits["query"].astype(str)
    hits["target"] = hits["target"].astype(str)
    print(f"ORF-vs-ORF hits: {len(hits):,} rows, "
          f"{hits['query'].nunique():,} queries with >=1 hit", flush=True)

    ann = pd.read_csv(R / "results/annotation/annotations.csv").set_index("Metadata_JCP2022")
    ann = ann[ann["has_go"].astype(bool)]
    splits = pd.read_csv(R / "results/splits/splits.csv").set_index("Metadata_JCP2022")
    sub = pd.read_csv(S / "fasta/struct_subset.csv")
    orf_sub = [str(i) for i in sub[sub.kind == "orf"].id]

    ids = sorted(set(orf_sub) & set(ann.index) & set(splits.index))
    Y = ann.loc[ids, CLASSES].to_numpy(dtype=np.float32)
    fold = splits.loc[ids, "homology_fold"].to_numpy()
    print(f"structural reference cohort: {len(ids):,} constructs", flush=True)

    z = np.load(R / "results/representations/esm2_mean.npz", allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    X = rep.loc[ids].to_numpy(dtype=np.float32)

    rng = np.random.default_rng(0)
    Y_shuf = Y[rng.permutation(len(Y))]

    preds = {k_: np.zeros_like(Y) for k_ in
             ("struct_bits", "struct_unweighted", "esm_seq", "struct_shuffled")}
    nb_counts = []
    for f in sorted(set(fold)):
        te, tr = fold == f, fold != f
        q = [ids[i] for i in np.where(te)[0]]
        r = [ids[i] for i in np.where(tr)[0]]
        sb, nnb = neighbour_scores(hits, q, r, Y[tr], a.k, True)
        su, _ = neighbour_scores(hits, q, r, Y[tr], a.k, False)
        ss, _ = neighbour_scores(hits, q, r, Y_shuf[tr], a.k, False)
        preds["struct_bits"][te] = sb
        preds["struct_unweighted"][te] = su
        preds["struct_shuffled"][te] = ss
        preds["esm_seq"][te] = knn_esm(X[te], X[tr], Y[tr], a.k)
        nb_counts.append(nnb)
        print(f"  fold {f}: {te.sum()} held out, "
              f"median {np.median(nnb):.0f} structural neighbours", flush=True)

    nb = np.concatenate(nb_counts)
    tabs = [metrics(Y, preds["struct_bits"], "struct_bits"),
            metrics(Y, preds["struct_unweighted"], "struct_unweighted"),
            metrics(Y, preds["esm_seq"], "esm_seq"),
            metrics(Y_shuf, preds["struct_shuffled"], "struct_shuffled")]
    val = pd.concat(tabs, ignore_index=True)
    val.to_csv(out / "binning_validation_struct.csv", index=False)

    print("\n=== E1 head-to-head, identical constructs and folds ===\n")
    piv = val.pivot_table(index="class", columns="method", values="roc_auc")
    order = ["esm_seq", "struct_unweighted", "struct_bits", "struct_shuffled"]
    piv = piv[[c for c in order if c in piv.columns]]
    piv["gain_vs_seq"] = (piv.get("struct_unweighted") - piv.get("esm_seq")).round(4)
    print(piv.round(4).to_string())
    means = val.groupby("method")[["roc_auc", "lift_over_chance"]].mean().round(4)
    print("\nmeans:\n" + means.to_string())

    gain = float(piv["gain_vs_seq"].mean())
    improved = int((piv["gain_vs_seq"] > 0).sum())
    reading = ("1: structure beats sequence" if gain >= 0.03 and improved >= 5
               else "2: equivalent" if abs(gain) < 0.03
               else "3: structure worse")
    print(f"\nmean ROC AUC gain (unweighted struct - seq): {gain:+.4f}  "
          f"classes improved: {improved}/7")
    print(f"E1 pre-specified reading -> {reading}")

    log = {"k": a.k, "n_reference": len(ids),
           "representation": "ProstT5 3Di via foldseek",
           "median_structural_neighbours": float(np.median(nb)),
           "queries_with_zero_neighbours": int((nb == 0).sum()),
           "mean_roc_auc": {m: float(val[val.method == m].roc_auc.mean())
                            for m in val.method.unique()},
           "mean_gain_vs_seq": round(gain, 4),
           "classes_improved": improved, "e1_reading": reading}

    # ---- argmax concentration control, on held-out ORF ----
    for tag in ("struct_unweighted", "esm_seq"):
        am = pd.Series([CLASSES[i] for i in preds[tag].argmax(axis=1)])
        log[f"argmax_{tag}"] = (am.value_counts(normalize=True).round(4)).to_dict()
    true_am = pd.Series([CLASSES[i] for i in Y.argmax(axis=1)])
    log["argmax_true"] = true_am.value_counts(normalize=True).round(4).to_dict()

    # ---- apply to de novo ----
    if dn_tsv.exists():
        dh = pd.read_csv(dn_tsv, sep="\t", names=cols)
        dh["query"] = dh["query"].astype(str); dh["target"] = dh["target"].astype(str)
        dn_ids = [str(i) for i in sub[sub.kind == "denovo"].id]
        sc, dnb = neighbour_scores(dh, dn_ids, ids, Y, a.k, False)
        dn = pd.DataFrame(sc, columns=CLASSES)
        dn.insert(0, "id", dn_ids)
        dn.insert(1, "n_neighbours", dnb)
        coh = pd.read_csv(R / "results/denovo/denovo_cohorts.csv").set_index("id")
        dn["cohort"] = [coh.cohort.get(i, "?") for i in dn_ids]
        dn["top_class"] = dn[CLASSES].idxmax(axis=1)
        dn["top_score"] = dn[CLASSES].max(axis=1)
        # A design with no structural neighbour has an all-zero score vector,
        # and idxmax would silently return the first class (membrane),
        # manufacturing a share out of nothing. Mark it instead.
        blank = dn.n_neighbours == 0
        dn.loc[blank, ["top_class", "top_score"]] = [pd.NA, np.nan]
        dn.to_csv(out / "denovo_class_scores_struct.csv", index=False)
        print(f"\nno structural neighbour: "
              + dn.assign(z=blank).groupby("cohort").z.mean().round(3).to_string())
        tab = dn[~blank].groupby(["cohort", "top_class"]).size().unstack(fill_value=0)
        tab = tab.div(tab.sum(axis=1), axis=0).round(3)
        print("\n=== de novo top-class shares (structural) ===\n" + tab.to_string())
        print(f"\ndesigns with zero structural neighbours: {(dnb == 0).sum()}/{len(dnb)}")
        log["denovo"] = {"n": len(dn), "n_scored": int((~blank).sum()),
                         "zero_neighbours": int((dnb == 0).sum()),
                         "median_top_score": round(float(dn.top_score.median()), 3)}

    (out / "structural_binning_log.json").write_text(json.dumps(log, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

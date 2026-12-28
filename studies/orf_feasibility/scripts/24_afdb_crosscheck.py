#!/usr/bin/env python
"""
Stage 24: AlphaFold cross-check for the structural arm (Addendum E1-note (d)).

E1-note (d) made ProstT5 the primary structural representation and promised
that the AFDB structures already fetched would be used to calibrate what that
choice gives up. This is that calibration, and it goes further than agreement:
on the constructs where a real AlphaFold structure exists, the *same* binning
is run on real coordinates, on ProstT5 3Di, and on ESM-2 sequence embeddings,
over identical constructs and identical homology folds.

Real coordinates also restore what E1-note (e) lost: TM-score is computable on
the AFDB arm, so this reports both the bit-score ranking used throughout and a
TM-score ranking, the measure E1 originally named.

The E1 structure-to-construct quality gate is applied here as specified:
each construct is matched to its AFDB entry's own sequence by MMseqs2, and
kept only at >=95% identity and >=90% coverage. Constructs failing it are
excluded and counted, rather than silently paired with a different isoform.

Power is limited by how many structures were fetched before the rate limit bit;
per-class counts are reported so that is visible rather than implied.

Usage: 24_afdb_crosscheck.py <study_root> [--k 25]
"""
from __future__ import annotations

import argparse
import os, json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
K = 25
MIN_ID, MIN_COV = 0.95, 0.90
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}
# Scratch for mmseqs/foldseek. Overridable with --tmp; it grows to several
# GB and is safe to delete afterwards.
TMP = os.path.join(os.environ.get("TMPDIR", "/tmp"), "protophen_afdb")


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def pdb_sequence(path):
    seq, seen = [], set()
    with open(path) as fh:
        for l in fh:
            if l.startswith("ATOM") and l[12:16].strip() == "CA":
                rid = l[22:27]
                if rid in seen:
                    continue
                seen.add(rid)
                seq.append(AA3.get(l[17:20].strip(), "X"))
    return "".join(seq)


def read_fasta(p):
    d, n, b = {}, None, []
    for line in open(p):
        line = line.rstrip()
        if line.startswith(">"):
            if n: d[n] = "".join(b)
            n, b = line[1:].split()[0], []
        else:
            b.append(line)
    if n: d[n] = "".join(b)
    return d


def write_fasta(p, items):
    with open(p, "w") as fh:
        for k, v in items:
            fh.write(f">{k}\n{v}\n")


def neighbour_scores(hits, qids, rids, labels, k, key="bits"):
    pos = {r: i for i, r in enumerate(rids)}
    out = np.zeros((len(qids), labels.shape[1]), dtype=np.float32)
    nnb = np.zeros(len(qids), dtype=int)
    by_q = dict(list(hits.groupby("query", sort=False)))
    for i, q in enumerate(qids):
        h = by_q.get(q)
        if h is None or h.empty: continue
        h = h[(h.target != q) & (h.target.isin(pos))]
        if h.empty: continue
        h = h.nlargest(k, key)
        idx = [pos[t] for t in h.target]
        nnb[i] = len(idx)
        out[i] = labels[idx].mean(axis=0)
    return out, nnb


def knn_esm(Q, R, labels, k):
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True).clip(min=1e-12)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True).clip(min=1e-12)
    sim = Qn @ Rn.T
    idx = np.argpartition(-sim, kth=min(k, sim.shape[1] - 1), axis=1)[:, :k]
    return labels[idx].mean(axis=1)


def metrics(Y, P, tag):
    rows = []
    for j, c in enumerate(CLASSES):
        y, s = Y[:, j], P[:, j]
        if y.sum() < 5: continue
        prev = float(y.mean()); thr = float(np.quantile(s, 1 - prev))
        p = (s >= thr).astype(int); tp = int(((p == 1) & (y == 1)).sum())
        prec = tp / max(int(p.sum()), 1); rec = tp / max(int(y.sum()), 1)
        rows.append({"method": tag, "class": c, "n_positive": int(y.sum()),
                     "roc_auc": round(float(roc_auc_score(y, s)), 4),
                     "avg_precision": round(float(average_precision_score(y, s)), 4),
                     "precision": round(prec, 4), "recall": round(rec, 4),
                     "lift_over_chance": round(prec / max(prev, 1e-9), 2)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study_root"); ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--tmp", default=None, help="scratch directory for "
                    "mmseqs/foldseek; defaults to $TMPDIR/protophen_afdb")
    a = ap.parse_args()
    R = Path(a.study_root); S = R / "results/structures"
    out = R / "results/structural_binning"; out.mkdir(parents=True, exist_ok=True)
    global TMP
    if a.tmp:
        TMP = a.tmp
    Path(TMP).mkdir(parents=True, exist_ok=True)

    pdbs = sorted((S / "afdb_pdb").glob("*.pdb"))
    print(f"AFDB structures on disk: {len(pdbs)}", flush=True)

    # ---- sequences out of the structures, for the E1 quality gate ----
    afdb_fa = S / "afdb_seqs.fasta"
    if not afdb_fa.exists():
        write_fasta(afdb_fa, [(p.stem, pdb_sequence(p)) for p in pdbs])
    afdb_seqs = read_fasta(afdb_fa)

    cmap = pd.read_csv(S / "uniprot_map_subset.csv")
    cmap = cmap[cmap.uniprot.isin(afdb_seqs)]
    orf_seqs = read_fasta(R / "results/dataset/sequences.fasta")
    cand = cmap[cmap.Metadata_JCP2022.astype(str).isin(orf_seqs)]
    print(f"constructs with a fetched structure: {len(cand)}", flush=True)

    q_fa = Path(TMP) / "constructs.fasta"
    write_fasta(q_fa, [(str(r.Metadata_JCP2022), orf_seqs[str(r.Metadata_JCP2022)])
                       for _, r in cand.iterrows()])
    aln = Path(TMP) / "gate.m8"
    if not aln.exists():
        run(["mmseqs", "easy-search", q_fa, afdb_fa, aln, Path(TMP) / "mm",
             "--format-output", "query,target,fident,qcov,tcov",
             "-s", "5.7", "--max-seqs", "50", "-e", "100", "--threads", "10"])
    g = pd.read_csv(aln, sep="\t", names=["query", "target", "fident", "qcov", "tcov"])
    g["query"] = g["query"].astype(str)
    want = dict(zip(cand.Metadata_JCP2022.astype(str), cand.uniprot))
    g = g[[want.get(q) == t for q, t in zip(g["query"], g.target)]]
    g = g[(g.fident >= MIN_ID) & (g.qcov >= MIN_COV)]
    keep = dict(zip(g["query"], g.target))
    print(f"pass E1 gate (>={MIN_ID:.0%} id, >={MIN_COV:.0%} cov): "
          f"{len(keep)}/{len(cand)} ({100*len(keep)/max(len(cand),1):.1f}%)", flush=True)

    # ---- foldseek DB from real coordinates ----
    afdbDB = S / "prostt5/afdbDB"
    if not Path(str(afdbDB) + ".dbtype").exists():
        run(["foldseek", "createdb", S / "afdb_pdb", afdbDB, "--threads", "10"])
    res = S / "afdb_vs_afdb.tsv"
    if not res.exists():
        run(["foldseek", "search", afdbDB, afdbDB, str(res) + ".db", TMP,
             "-a", "--max-seqs", "1000", "-e", "1000", "--threads", "10"])
        run(["foldseek", "convertalis", afdbDB, afdbDB, str(res) + ".db", res,
             "--format-output", "query,target,fident,alnlen,evalue,bits,alntmscore",
             "--threads", "10"])

    cols = ["query", "target", "fident", "alnlen", "evalue", "bits", "alntmscore"]
    hits = pd.read_csv(res, sep="\t", names=cols)
    for c in ("query", "target"):
        hits[c] = hits[c].astype(str).str.replace(r"\.pdb(\.gz)?$", "", regex=True)
    hits["alntmscore"] = pd.to_numeric(hits.alntmscore, errors="coerce").fillna(0)

    ann = pd.read_csv(R / "results/annotation/annotations.csv").set_index("Metadata_JCP2022")
    ann = ann[ann["has_go"].astype(bool)]
    splits = pd.read_csv(R / "results/splits/splits.csv").set_index("Metadata_JCP2022")
    ids = sorted(set(keep) & set(ann.index.astype(str)) & set(splits.index.astype(str)))
    print(f"cross-check cohort: {len(ids)} constructs", flush=True)
    if len(ids) < 200:
        print("too few constructs for a meaningful comparison; stopping")
        return 0

    acc = [keep[i] for i in ids]
    Y = ann.loc[ids, CLASSES].to_numpy(dtype=np.float32)
    fold = splits.loc[ids, "homology_fold"].to_numpy()
    z = np.load(R / "results/representations/esm2_mean.npz", allow_pickle=True)
    rep = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    X = rep.loc[ids].to_numpy(dtype=np.float32)

    # ProstT5 hits, restricted to the same constructs
    pt5 = pd.read_csv(S / "orf_vs_orf.tsv", sep="\t",
                      names=["query", "target", "fident", "alnlen", "evalue", "bits"])
    pt5["query"] = pt5["query"].astype(str); pt5["target"] = pt5["target"].astype(str)

    # accession-keyed hits -> construct-keyed, so all three share an index
    a2c = {}
    for i, A in zip(ids, acc):
        a2c.setdefault(A, []).append(i)
    rows = []
    sub = hits[hits["query"].isin(a2c) & hits.target.isin(a2c)]
    for q, t, b, tm in zip(sub["query"], sub.target, sub.bits, sub.alntmscore):
        for qi in a2c[q]:
            for ti in a2c[t]:
                rows.append((qi, ti, b, tm))
    afdb_hits = pd.DataFrame(rows, columns=["query", "target", "bits", "alntmscore"])

    preds = {k_: np.zeros_like(Y) for k_ in
             ("afdb_bits", "afdb_tm", "prostt5", "esm_seq")}
    for f in sorted(set(fold)):
        te, tr = fold == f, fold != f
        q = [ids[i] for i in np.where(te)[0]]
        r = [ids[i] for i in np.where(tr)[0]]
        preds["afdb_bits"][te], _ = neighbour_scores(afdb_hits, q, r, Y[tr], a.k, "bits")
        preds["afdb_tm"][te], _ = neighbour_scores(afdb_hits, q, r, Y[tr], a.k, "alntmscore")
        preds["prostt5"][te], _ = neighbour_scores(pt5, q, r, Y[tr], a.k, "bits")
        preds["esm_seq"][te] = knn_esm(X[te], X[tr], Y[tr], a.k)

    val = pd.concat([metrics(Y, preds[m], m) for m in preds], ignore_index=True)
    val.to_csv(out / "afdb_crosscheck.csv", index=False)
    piv = val.pivot_table(index="class", columns="method", values="roc_auc")
    order = [c for c in ["esm_seq", "prostt5", "afdb_bits", "afdb_tm"] if c in piv]
    print("\n=== identical constructs, identical folds: ROC AUC ===\n")
    print(piv[order].round(4).to_string())
    print("\nmeans:\n" + val.groupby("method").roc_auc.mean().round(4).to_string())

    log = {"n_structures": len(pdbs), "n_constructs_with_structure": len(cand),
           "gate_pass": len(keep), "gate_pass_frac": round(len(keep)/max(len(cand),1), 4),
           "n_cohort": len(ids), "k": a.k,
           "mean_roc_auc": val.groupby("method").roc_auc.mean().round(4).to_dict(),
           "class_counts": {c: int(Y[:, j].sum()) for j, c in enumerate(CLASSES)}}
    (out / "afdb_crosscheck_log.json").write_text(json.dumps(log, indent=2))
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

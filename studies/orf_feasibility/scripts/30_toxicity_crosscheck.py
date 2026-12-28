#!/usr/bin/env python
"""
Stage 30 (Addendum F4): does predicted phenotypic magnitude track toxicity?

ToxSynFilter is the only de novo cohort in this study carrying a MEASURED
outcome: an E. coli pooled-depletion effect size and a binary toxicity call for
3,084 peptides. Everything else about de novo designs here is extrapolation.

The test: fit the frozen stage-6 model on all ORF constructs, apply it to each
design's ESM-2 embedding, and take the predicted profile's distance from the
training mean as predicted phenotypic MAGNITUDE -- how much phenotype the model
expects, as distinct from how confidently it can predict it.

Expected to fail, and recorded as expected to fail before running. The endpoint
is wrong in three independent ways: a prokaryote rather than U2OS, membrane
disruption rather than morphology, and 20-38 aa peptides that C0 already
excluded on length support. A positive result would need its own explanation
before it could be believed.

It is run because an expectation is not a falsification.

Outputs (to --outdir):
    toxicity_results.csv     per-test statistics
    design_predictions.csv   per-design magnitude, effect, toxic call
    toxicity_log.json

Run:
    python scripts/30_toxicity_crosscheck.py \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --orf-rep studies/orf_feasibility/results/representations/esm2_meanvar.npz \
        --denovo-rep studies/orf_feasibility/results/denovo/representations/esm2_meanvar.npz \
        --cohorts studies/orf_feasibility/results/denovo/denovo_cohorts.csv \
        --competence studies/orf_feasibility/results/denovo/denovo_competence.csv \
        --outdir studies/orf_feasibility/results/toxicity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA_GRID = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--orf-rep", required=True, type=Path)
    p.add_argument("--denovo-rep", required=True, type=Path)
    p.add_argument("--cohorts", required=True, type=Path)
    p.add_argument("--competence", type=Path, default=None)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC, ties at 0.5."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def main() -> None:
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    log: dict[str, object] = {}

    cons = pd.read_parquet(a.consensus)
    feats = [c for c in cons.columns if not c.startswith("Metadata_")]
    cons = cons.set_index("Metadata_JCP2022")

    z = np.load(a.orf_rep, allow_pickle=True)
    orf = pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])
    ids = sorted(set(cons.index) & set(orf.index))
    X = orf.loc[ids].to_numpy(np.float64)
    Y = cons.loc[ids, feats].to_numpy(np.float64)
    print(f"ORF training set: {len(ids):,} constructs x {len(feats)} features")

    zd = np.load(a.denovo_rep, allow_pickle=True)
    dn = pd.DataFrame(zd["X"], index=[str(i) for i in zd["ids"]])

    co = pd.read_csv(a.cohorts)
    # The embedding store is keyed "<cohort>|<id>", the cohort table on bare id.
    # Join on the composite key rather than the bare one, or every design is
    # silently dropped.
    co["key"] = co["cohort"].astype(str) + "|" + co["id"].astype(str)
    tox = co[co.cohort == "ToxSynFilter"].copy()
    tox = tox[tox.key.isin(dn.index)]
    print(f"ToxSynFilter designs with embeddings: {len(tox):,}")
    log["n_designs"] = int(len(tox))
    log["toxic_rate"] = float(tox["toxic"].mean())

    # ---- fit on all ORF constructs, alpha by 3-fold CV ----
    mu, sd = X.mean(0), X.std(0).clip(min=1e-12)
    Xs = (X - mu) / sd
    assign = rng.integers(0, 3, size=len(Xs))
    s, V = np.linalg.eigh(Xs.T @ Xs)
    s = np.clip(s, 0, None)

    best_a, best_sc = ALPHA_GRID[0], -np.inf
    for al in ALPHA_GRID:
        sc = []
        for k in range(3):
            itr, iva = assign != k, assign == k
            Xi = Xs[itr]
            si, Vi = np.linalg.eigh(Xi.T @ Xi)
            si = np.clip(si, 0, None)
            Mi = (Vi.T @ Xi.T) @ Y[itr]
            pv = ((Xs[iva] @ Vi) * (1.0 / (si + al))) @ Mi
            yv = Y[iva]
            sc.append(1 - ((yv - pv) ** 2).sum() /
                      max(((yv - yv.mean(0)) ** 2).sum(), 1e-12))
        if np.mean(sc) > best_sc:
            best_a, best_sc = al, float(np.mean(sc))
    print(f"alpha = {best_a:g} (inner CV R^2 {best_sc:.4f})")
    log["alpha"] = best_a

    M = (V.T @ Xs.T) @ Y
    train_mean = Y.mean(0)

    Xd = (dn.loc[tox.key].to_numpy(np.float64) - mu) / sd
    pred = ((Xd @ V) * (1.0 / (s + best_a))) @ M
    magnitude = np.linalg.norm(pred - train_mean, axis=1)

    # ORF reference, so the de novo magnitudes can be read against something
    pred_orf = ((Xs @ V) * (1.0 / (s + best_a))) @ M
    mag_orf = np.linalg.norm(pred_orf - train_mean, axis=1)
    log["magnitude_orf_median"] = float(np.median(mag_orf))
    log["magnitude_denovo_median"] = float(np.median(magnitude))

    out = pd.DataFrame({
        "id": tox.id.to_numpy(), "magnitude": magnitude,
        "effect": tox.effect.to_numpy(), "toxic": tox.toxic.to_numpy(),
        "length": tox.length.to_numpy(),
    })
    if a.competence and a.competence.exists():
        comp = pd.read_csv(a.competence).set_index("id")
        out = out.join(comp[["pred_advantage", "top_class"]], on="id")

    rows = []

    def record(name, x, y, kind):
        m = np.isfinite(x) & np.isfinite(y)
        if kind == "spearman":
            r, p = stats.spearmanr(x[m], y[m])
            rows.append({"test": name, "kind": "spearman", "n": int(m.sum()),
                         "statistic": float(r), "p_value": float(p)})
        else:
            v = auc(x[m], y[m].astype(int))
            pos = int((y[m] == 1).sum())
            _, p = stats.mannwhitneyu(x[m][y[m] == 1], x[m][y[m] == 0],
                                      alternative="two-sided")
            rows.append({"test": name, "kind": "auc", "n": int(m.sum()),
                         "statistic": v, "p_value": float(p), "n_pos": pos})

    record("magnitude_vs_effect", out.magnitude.to_numpy(), out.effect.to_numpy(), "spearman")
    record("magnitude_vs_toxic", out.magnitude.to_numpy(), out.toxic.to_numpy(), "auc")
    record("length_vs_effect", out.length.to_numpy(float), out.effect.to_numpy(), "spearman")
    record("magnitude_vs_length", out.magnitude.to_numpy(), out.length.to_numpy(float), "spearman")
    if "pred_advantage" in out.columns:
        record("competence_vs_effect", out.pred_advantage.to_numpy(),
               out.effect.to_numpy(), "spearman")
        record("competence_vs_toxic", out.pred_advantage.to_numpy(),
               out.toxic.to_numpy(), "auc")

    # shuffled control: the magnitude values permuted across designs
    perm = rng.permutation(len(out))
    record("SHUFFLED_magnitude_vs_effect", out.magnitude.to_numpy()[perm],
           out.effect.to_numpy(), "spearman")

    # length is the obvious confound: partial Spearman, magnitude vs effect | length
    m = np.isfinite(out.magnitude) & np.isfinite(out.effect)
    rm = stats.rankdata(out.magnitude[m]); re_ = stats.rankdata(out.effect[m])
    rl = stats.rankdata(out.length[m].astype(float))
    def resid(v, c):
        c1 = np.c_[np.ones_like(c), c]
        return v - c1 @ np.linalg.lstsq(c1, v, rcond=None)[0]
    if m.sum() >= 3:
        pr, pp = stats.pearsonr(resid(rm, rl), resid(re_, rl))
        rows.append({"test": "magnitude_vs_effect_PARTIAL_on_length",
                     "kind": "partial_spearman", "n": int(m.sum()),
                     "statistic": float(pr), "p_value": float(pp)})

    res = pd.DataFrame(rows)
    res.to_csv(a.outdir / "toxicity_results.csv", index=False)
    out.to_csv(a.outdir / "design_predictions.csv", index=False)
    (a.outdir / "toxicity_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nORF predicted magnitude    median {np.median(mag_orf):.4f}")
    print(f"de novo predicted magnitude median {np.median(magnitude):.4f}")
    print("\n=== tests ===")
    print(res.to_string(index=False))
    print(f"\nWrote -> {a.outdir}")


if __name__ == "__main__":
    main()

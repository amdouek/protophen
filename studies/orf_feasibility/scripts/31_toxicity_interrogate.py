#!/usr/bin/env python
"""
Stage 31 (Addendum F4-note): is the toxicity correlation real, or composition?

F4 pre-registered that predicted phenotypic magnitude would NOT track
ToxSynFilter toxicity, and that a positive result "would need its own
explanation before it could be believed". It came back positive
(Spearman -0.182, p = 2.7e-24; AUC 0.573). This is that explanation attempt.

The mundane alternative is a common cause. Peptides that deplete in a
prokaryotic pooled screen are typically hydrophobic or cationic membrane
disruptors. Hydrophobic human proteins are membrane proteins, which have large
Cell Painting phenotypes. So hydrophobicity could drive BOTH the measured
depletion and the predicted magnitude, with no transfer of anything learned
about morphology.

Tests:
  1. what magnitude is made of  -- magnitude vs each of 21 physicochemical
     descriptors, to see whether it is simply a hydrophobicity probe
  2. partial correlation       -- magnitude vs effect, residualising BOTH on
     the full ranked physchem block. If this collapses, it is composition.
  3. representation swap       -- refit magnitude from physchem only, and from
     amino-acid composition only. If a 21-d descriptor reproduces the
     correlation, ESM-2 is not contributing protein knowledge.
  4. direct baselines          -- individual physchem descriptors vs effect,
     so the comparison is against the best simple alternative, not against
     nothing.
  5. alpha sensitivity         -- stage 6's alpha rule picked the grid maximum
     with a NEGATIVE inner-CV R^2, so the fitted model is nearly flat. Is the
     correlation an artefact of extreme regularisation?

Outputs (to --outdir):
    interrogation.csv
    magnitude_physchem.csv
    interrogate_log.json

Run:
    python scripts/31_toxicity_interrogate.py \
        --consensus studies/orf_feasibility/results/dataset/consensus.parquet \
        --orf-reps studies/orf_feasibility/results/representations \
        --denovo-reps studies/orf_feasibility/results/denovo/representations \
        --cohorts studies/orf_feasibility/results/denovo/denovo_cohorts.csv \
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

PHYSCHEM_NAMES = [
    "length", "log10_length", "mw", "log10_mw", "isoelectric_point",
    "charge_ph7", "charge_per_residue", "gravy_hydropathy", "aromatic_frac",
    "pos_frac", "neg_frac", "pos_minus_neg", "pos_plus_neg",
    "helix_prop", "sheet_prop", "turn_prop", "aliphatic_index",
    "aa_entropy", "frac_C", "frac_G", "frac_P",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--consensus", required=True, type=Path)
    p.add_argument("--orf-reps", required=True, type=Path)
    p.add_argument("--denovo-reps", required=True, type=Path)
    p.add_argument("--cohorts", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_npz(path: Path) -> pd.DataFrame:
    z = np.load(path, allow_pickle=True)
    return pd.DataFrame(z["X"], index=[str(i) for i in z["ids"]])


def fit_magnitude(Xtr, Ytr, Xte, alpha=None, rng=None):
    """Ridge ORF -> profile; return design magnitudes and the alpha used."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clip(min=1e-12)
    Xs, Xd = (Xtr - mu) / sd, (Xte - mu) / sd
    s, V = np.linalg.eigh(Xs.T @ Xs)
    s = np.clip(s, 0, None)
    M = (V.T @ Xs.T) @ Ytr

    if alpha is None:
        assign = rng.integers(0, 3, size=len(Xs))
        best_a, best_sc = ALPHA_GRID[0], -np.inf
        for al in ALPHA_GRID:
            sc = []
            for k in range(3):
                itr, iva = assign != k, assign == k
                Xi = Xs[itr]
                si, Vi = np.linalg.eigh(Xi.T @ Xi)
                si = np.clip(si, 0, None)
                Mi = (Vi.T @ Xi.T) @ Ytr[itr]
                pv = ((Xs[iva] @ Vi) * (1.0 / (si + al))) @ Mi
                yv = Ytr[iva]
                sc.append(1 - ((yv - pv) ** 2).sum() /
                          max(((yv - yv.mean(0)) ** 2).sum(), 1e-12))
            if np.mean(sc) > best_sc:
                best_a, best_sc = al, float(np.mean(sc))
        alpha = best_a

    tm = Ytr.mean(0)
    pred = ((Xd @ V) * (1.0 / (s + alpha))) @ M
    return np.linalg.norm(pred - tm, axis=1), alpha


def nan_spearman(x, y):
    """Spearman over the pairwise-complete rows. A handful of ToxSynFilter
    designs carry no depletion effect; scipy propagates those to NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan"), float("nan"), int(m.sum())
    r, pv = stats.spearmanr(x[m], y[m])
    return float(r), float(pv), int(m.sum())


def partial_spearman(x, y, Z):
    """Spearman of x,y after residualising both on the ranked columns of Z."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    rx, ry = stats.rankdata(x[m]), stats.rankdata(y[m])
    rz = np.column_stack([stats.rankdata(Z[m][:, j]) for j in range(Z.shape[1])])
    rz = np.c_[np.ones(len(rz)), rz]
    bx = np.linalg.lstsq(rz, rx, rcond=None)[0]
    by = np.linalg.lstsq(rz, ry, rcond=None)[0]
    ex, ey = rx - rz @ bx, ry - rz @ by
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p), int(m.sum())


def main() -> None:
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows: list[dict] = []
    log: dict[str, object] = {}

    cons = pd.read_parquet(a.consensus)
    feats = [c for c in cons.columns if not c.startswith("Metadata_")]
    cons = cons.set_index("Metadata_JCP2022")

    co = pd.read_csv(a.cohorts)
    co["key"] = co["cohort"].astype(str) + "|" + co["id"].astype(str)
    tox = co[co.cohort == "ToxSynFilter"].copy()

    reps = ["esm2_meanvar", "physchem", "aa_comp"]
    orf_reps = {r: load_npz(a.orf_reps / f"{r}.npz") for r in reps}
    dn_reps = {r: load_npz(a.denovo_reps / f"{r}.npz") for r in reps}

    ids = sorted(set(cons.index) & set.intersection(*[set(d.index) for d in orf_reps.values()]))
    keys = [k for k in tox.key if all(k in d.index for d in dn_reps.values())]
    tox = tox[tox.key.isin(keys)].reset_index(drop=True)
    Y = cons.loc[ids, feats].to_numpy(np.float64)
    effect = tox.effect.to_numpy(np.float64)
    toxic = tox.toxic.to_numpy(np.float64)
    print(f"ORF {len(ids):,} constructs; ToxSynFilter {len(tox):,} designs")
    log["n_orf"], log["n_designs"] = len(ids), int(len(tox))

    PC = dn_reps["physchem"].loc[tox.key].to_numpy(np.float64)

    mags: dict[str, np.ndarray] = {}
    for r in reps:
        Xtr = orf_reps[r].loc[ids].to_numpy(np.float64)
        Xte = dn_reps[r].loc[tox.key].to_numpy(np.float64)
        mag, alpha = fit_magnitude(Xtr, Y, Xte, rng=rng)
        mags[r] = mag
        sr, sp, sn = nan_spearman(mag, effect)
        u = stats.mannwhitneyu(mag[toxic == 1], mag[toxic == 0])
        auc = float(u.statistic / ((toxic == 1).sum() * (toxic == 0).sum()))
        rows.append({"test": f"magnitude[{r}]_vs_effect", "kind": "spearman",
                     "n": sn, "statistic": float(sr), "p_value": float(sp),
                     "alpha": alpha})
        rows.append({"test": f"magnitude[{r}]_vs_toxic", "kind": "auc",
                     "n": len(mag), "statistic": auc,
                     "p_value": float(u.pvalue), "alpha": alpha})
        print(f"  {r:14} alpha={alpha:7g}  rho={sr:+.4f}  AUC={auc:.4f}")

    # ---- 1. what is magnitude made of? ----
    print("\n=== magnitude[esm2] vs physicochemical descriptors ===")
    pc_rows = []
    for j, nm in enumerate(PHYSCHEM_NAMES):
        r1, p1, _ = nan_spearman(mags["esm2_meanvar"], PC[:, j])
        r2, p2, _ = nan_spearman(PC[:, j], effect)
        pc_rows.append({"descriptor": nm, "rho_vs_magnitude": float(r1),
                        "p_vs_magnitude": float(p1),
                        "rho_vs_effect": float(r2), "p_vs_effect": float(p2)})
    pcdf = pd.DataFrame(pc_rows).sort_values("rho_vs_magnitude",
                                             key=lambda s: -s.abs())
    pcdf.to_csv(a.outdir / "magnitude_physchem.csv", index=False)
    print(pcdf.head(8).to_string(index=False))

    # ---- 2. partial correlation on the physchem block ----
    print("\n=== partial correlations ===")
    for r in reps:
        pr, pp, n = partial_spearman(mags[r], effect, PC)
        rows.append({"test": f"magnitude[{r}]_vs_effect_PARTIAL_physchem_block",
                     "kind": "partial_spearman", "n": n,
                     "statistic": pr, "p_value": pp, "alpha": np.nan})
        print(f"  {r:14} partial rho = {pr:+.4f}  p = {pp:.3g}")

    # gravy alone, the single most likely common cause
    g = PC[:, PHYSCHEM_NAMES.index("gravy_hydropathy")][:, None]
    pr, pp, n = partial_spearman(mags["esm2_meanvar"], effect, g)
    rows.append({"test": "magnitude[esm2]_vs_effect_PARTIAL_gravy_only",
                 "kind": "partial_spearman", "n": n, "statistic": pr,
                 "p_value": pp, "alpha": np.nan})
    print(f"  {'gravy only':14} partial rho = {pr:+.4f}  p = {pp:.3g}")

    # ---- 4. best single descriptor as a direct baseline ----
    best = pcdf.reindex(pcdf.rho_vs_effect.abs().sort_values(ascending=False).index).iloc[0]
    rows.append({"test": f"BASELINE_{best.descriptor}_vs_effect", "kind": "spearman",
                 "n": len(effect), "statistic": float(best.rho_vs_effect),
                 "p_value": float(best.p_vs_effect), "alpha": np.nan})
    print(f"\nbest single descriptor vs effect: {best.descriptor} "
          f"rho={best.rho_vs_effect:+.4f}")

    # ---- 5. alpha sensitivity ----
    print("\n=== alpha sensitivity (esm2) ===")
    Xtr = orf_reps["esm2_meanvar"].loc[ids].to_numpy(np.float64)
    Xte = dn_reps["esm2_meanvar"].loc[tox.key].to_numpy(np.float64)
    for al in ALPHA_GRID:
        mag, _ = fit_magnitude(Xtr, Y, Xte, alpha=al)
        sr, sp, sn = nan_spearman(mag, effect)
        rows.append({"test": "alpha_sensitivity", "kind": "spearman",
                     "n": sn, "statistic": float(sr),
                     "p_value": float(sp), "alpha": al})
        print(f"  alpha={al:<8g} rho={sr:+.4f}  p={sp:.3g}")

    # ---- 6. the decisive test: does the ORF detour add anything? ----
    # "Predicted phenotypic magnitude" routes the sequence through a model
    # trained on human Cell Painting. If that detour carries real transferable
    # knowledge it should beat predicting the depletion effect DIRECTLY from the
    # same representation. If it does not, the ORF model is a lossy
    # composition detector and the result is about composition, not morphology.
    print("\n=== direct prediction of effect vs the ORF detour ===")
    fin = np.isfinite(effect)
    yv_all = effect[fin]
    kf = rng.integers(0, 5, size=int(fin.sum()))
    for r in reps:
        Xd_all = dn_reps[r].loc[tox.key].to_numpy(np.float64)[fin]
        oof = np.zeros_like(yv_all)
        for k in range(5):
            itr, ite = kf != k, kf == k
            Xi, Xj = Xd_all[itr], Xd_all[ite]
            mu, sd = Xi.mean(0), Xi.std(0).clip(min=1e-12)
            Xi, Xj = (Xi - mu) / sd, (Xj - mu) / sd
            si, Vi = np.linalg.eigh(Xi.T @ Xi)
            si = np.clip(si, 0, None)
            Mi = (Vi.T @ Xi.T) @ yv_all[itr]
            best, bs = ALPHA_GRID[0], -np.inf
            for al in ALPHA_GRID:
                pv = ((Xi @ Vi) * (1.0 / (si + al))) @ Mi
                sc = -np.mean((yv_all[itr] - pv) ** 2)
                if sc > bs:
                    best, bs = al, sc
            oof[ite] = ((Xj @ Vi) * (1.0 / (si + best))) @ Mi
        dr, dp, dn_ = nan_spearman(oof, yv_all)
        det, detp, _ = nan_spearman(mags[r], effect)
        rows.append({"test": f"DIRECT_effect_from[{r}]", "kind": "spearman",
                     "n": dn_, "statistic": dr, "p_value": dp, "alpha": np.nan})
        print(f"  {r:14} direct |rho|={abs(dr):.4f}   via ORF detour "
              f"|rho|={abs(det):.4f}   direct is "
              f"{abs(dr)/max(abs(det),1e-9):.2f}x")

    res = pd.DataFrame(rows)
    res.to_csv(a.outdir / "interrogation.csv", index=False)
    (a.outdir / "interrogate_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nWrote -> {a.outdir}")


if __name__ == "__main__":
    main()

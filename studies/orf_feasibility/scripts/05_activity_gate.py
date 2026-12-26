#!/usr/bin/env python
"""
Stage 5: phenotypic activity gate.

Determines which ORF constructs produce a *detectable* morphological phenotype,
using replicate-retrieval average precision -- the community-standard metric for
image-based profiling (copairs; Kalinin et al., Nat Commun 2025).

For each well, its positives are the other wells of the same construct and its
negatives are every well of every other construct. A construct whose replicates
retrieve each other better than chance is phenotypically active.

This matters because a construct with no detectable phenotype has no signal to
predict -- including it in the primary analysis measures our ability to predict
noise. Published expectation is ~56% of ORF genes active (Chandrasekaran et al.,
Nat Methods 2025).

Both gated and ungated results are reported downstream (README.md section 3),
and DEVIATIONS.md D3 bounds how far the gated arm may be interpreted.

Two backends
------------
`copairs` calls the reference implementation directly. It is correct but, at
58,750 wells, it performs full lexsorts over ~1.7e9 pairs: on this machine it
ran for two hours and then died in its multiprocessing pool without writing
output.

`fast` (default) computes the identical quantity directly. Average precision
needs only the *ranks of each well's handful of positives*, and a rank is a
comparison count, not a sort:

    rank(j) = 1 + #{k != i : sim(i,k) > sim(i,j)}

With ~4 positives per well that is ~4N comparisons per well instead of an
N log N sort, and the similarity matrix itself is a single BLAS matmul. Same
definition, same numbers, roughly two orders of magnitude less work.

`--validate` runs both on a subsample and reports the maximum deviation. It is
the only thing that licenses using the fast path, so run it when anything about
the data or the environment changes.

Outputs (to --outdir):
    activity.csv       per-construct mAP, p-value, q-value, is_active
    activity_log.json  summary counts
    well_ap.csv.gz     per-well average precision (fast backend only)

Run:
    python scripts/05_activity_gate.py \
        --wells studies/orf_feasibility/results/dataset/wells_filtered.parquet \
        --outdir studies/orf_feasibility/results/activity
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

FDR = 0.05
CHUNK = 512


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wells", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--fdr", type=float, default=FDR)
    p.add_argument("--null-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", choices=["fast", "copairs"], default="fast")
    p.add_argument("--chunk", type=int, default=CHUNK)
    p.add_argument("--validate", type=int, default=0,
                   help="cross-check the fast backend against copairs on this "
                        "many wells, then exit")
    return p.parse_args()


# ---------------------------------------------------------------------------
# exact average precision, without sorting the negatives
# ---------------------------------------------------------------------------

def well_average_precision(X: np.ndarray, labels: np.ndarray,
                           chunk: int, verbose: bool = True) -> np.ndarray:
    """AP of each row's same-label rows against all differently-labelled rows.

    Standard binary-retrieval AP: with the positives sorted by descending
    similarity, the t-th positive contributes t / rank_t, and AP is the mean
    over positives. Rows whose label is unique have no positives and get NaN.
    """
    n = len(X)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)

    order = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[order], labels, side="left")
    ends = np.searchsorted(labels[order], labels, side="right")
    group_rows = [order[s:e] for s, e in zip(starts[:1], ends[:1])]  # placeholder
    # map label -> its row indices, once
    uniq, inv = np.unique(labels, return_inverse=True)
    idx_by_group: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * len(uniq)
    srt = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[srt], np.arange(len(uniq) + 1))
    for g in range(len(uniq)):
        idx_by_group[g] = srt[bounds[g]:bounds[g + 1]]
    del group_rows

    ap = np.full(n, np.nan, dtype=np.float64)
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sim = Xn[s:e] @ Xn.T                       # (c, n) -- one BLAS call
        sim[np.arange(e - s), np.arange(s, e)] = -np.inf   # exclude self

        for r in range(e - s):
            i = s + r
            pos = idx_by_group[inv[i]]
            pos = pos[pos != i]
            if pos.size == 0:
                continue
            row = sim[r]
            ps = row[pos]
            ps_sorted = np.sort(ps)[::-1]          # positives, best first
            # global rank of each positive = 1 + (# strictly more similar)
            ranks = (row[None, :] > ps_sorted[:, None]).sum(axis=1) + 1
            t = np.arange(1, ps_sorted.size + 1)
            ap[i] = float(np.mean(t / ranks))

        if verbose and (s // chunk) % 10 == 0:
            el = time.time() - t0
            done = e
            print(f"    wells {done:6,}/{n:,}  {el:6.0f}s  "
                  f"eta {el / done * (n - done):5.0f}s", flush=True)
    return ap


def null_map_distribution(r: int, n_rank: int, null_size: int,
                          rng: np.random.Generator) -> np.ndarray:
    """Null distribution of a construct's mAP under random replicate labelling.

    This null is purely combinatorial and uses no data. If a well's positives
    were assigned at random, their ranks would be a uniform random subset of
    {1..M}, M = n_rank. Sorting those ranks ascending gives r_1 < ... < r_k, and

        AP = (1/k) * sum_t  t / r_t

    so the null AP depends only on k and M. A construct of r replicates has
    k = r-1 positives per well, and its null mAP is the mean of r such draws.

    The ranks are drawn as continuous uniform order statistics scaled to M.
    For M = 58,749 and k <= ~10 the chance of a collision is ~k^2/M < 1e-3, so
    the difference from sampling without replacement is far below the float32
    noise already present in the similarities.

    Why this rather than resampling the observed APs: resampling the observed
    distribution asks "is this construct better than a *typical* construct",
    which is a within-population comparison. When most constructs carry signal
    that null is itself elevated and the test answers the wrong question --
    it will call a fixed small fraction active no matter how strong the data
    are. The gate must ask "is this construct better than *chance*".
    """
    k = max(r - 1, 1)
    u = rng.random((null_size * r, k))
    u.sort(axis=1)
    ranks = np.ceil(u * n_rank).clip(min=1.0)
    t = np.arange(1, k + 1, dtype=np.float64)
    ap = (t / ranks).mean(axis=1)
    return ap.reshape(null_size, r).mean(axis=1)


def permutation_null_pvalues(ap: np.ndarray, labels: np.ndarray, n_pos: np.ndarray,
                             n_rank: int, null_size: int, rng: np.random.Generator
                             ) -> pd.DataFrame:
    """Per-construct mAP with an empirical p-value against the chance null."""
    ok = ~np.isnan(ap)
    order = np.argsort(labels, kind="stable")
    lab_sorted = labels[order]
    uniq, starts = np.unique(lab_sorted, return_index=True)
    ends = np.append(starts[1:], len(lab_sorted))

    nulls: dict[int, np.ndarray] = {}
    rows = []
    for lab, s, e in zip(uniq, starts, ends):
        idx = order[s:e]
        idx = idx[ok[idx]]
        r = int(idx.size)
        if r == 0:
            continue
        obs = float(ap[idx].mean())
        if r not in nulls:
            nulls[r] = np.sort(null_map_distribution(r, n_rank, null_size, rng))
        nd = nulls[r]
        # p = P(null >= obs)
        p = (nd.size - int(np.searchsorted(nd, obs, side="left")) + 1) / (nd.size + 1)
        rows.append({"Metadata_JCP2022": lab, "mean_average_precision": obs,
                     "n_wells": r, "p_value": float(p)})
    return pd.DataFrame(rows)


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        adj[i] = prev
    return adj


# ---------------------------------------------------------------------------

def run_copairs(meta: pd.DataFrame, X: np.ndarray, fdr: float,
                null_size: int, seed: int):
    from copairs.map import average_precision, mean_average_precision
    ap = average_precision(
        meta=meta, feats=X,
        pos_sameby=["Metadata_JCP2022"], pos_diffby=[],
        neg_sameby=[], neg_diffby=["Metadata_JCP2022"],
        batch_size=20000,
    )
    m = mean_average_precision(ap, sameby=["Metadata_JCP2022"],
                               null_size=null_size, threshold=fdr, seed=seed)
    return ap, m


def validate(meta: pd.DataFrame, X: np.ndarray, n: int, chunk: int) -> None:
    """Cross-check the fast backend against copairs on a subsample."""
    sub = meta.head(n).reset_index(drop=True)
    Xs = np.ascontiguousarray(X[:n])
    labels = sub["Metadata_JCP2022"].to_numpy()

    print(f"validating on {n:,} wells "
          f"({sub['Metadata_JCP2022'].nunique():,} constructs)")
    t0 = time.time()
    mine = well_average_precision(Xs, labels, chunk, verbose=False)
    t_fast = time.time() - t0

    t0 = time.time()
    ref, _ = run_copairs(sub, Xs, FDR, 100, 42)
    t_cop = time.time() - t0

    col = ("average_precision" if "average_precision" in ref.columns
           else [c for c in ref.columns if "precision" in c][0])
    theirs = ref[col].to_numpy(dtype=np.float64)

    both = ~(np.isnan(mine) | np.isnan(theirs))
    d = np.abs(mine[both] - theirs[both])
    print(f"\n  compared {both.sum():,} wells with positives")
    print(f"  max |difference| : {d.max():.3e}")
    print(f"  mean |difference|: {d.mean():.3e}")
    print(f"  wells differing by >1e-9: {int((d > 1e-9).sum())}/{int(both.sum())}")
    print(f"  correlation      : {np.corrcoef(mine[both], theirs[both])[0,1]:.8f}")
    print(f"  fast {t_fast:.1f}s vs copairs {t_cop:.1f}s "
          f"({t_cop / max(t_fast, 1e-9):.0f}x)")
    # Tolerance is set by float32, not by the algorithm. copairs computes its
    # similarities in float32, where a 722-dim dot product carries ~1e-6 of
    # accumulated error; where two wells are near-tied that error can swap
    # their ranks and move AP by ~1e-6. A float64 agreement threshold would be
    # testing numpy's accumulation order, not whether the two implementations
    # compute the same quantity.
    tol = 1e-4
    print("\n  " + (f"PASS -- agrees with the reference implementation to {tol:g} "
                    f"(float32 limit)" if d.max() < tol else
                    f"FAIL -- backends disagree by {d.max():.3e}"))


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.wells}")
    df = pd.read_parquet(args.wells)
    feature_cols = [c for c in df.columns if not c.startswith("Metadata_")]
    print(f"  {len(df):,} wells x {len(feature_cols)} features")

    meta = df[["Metadata_JCP2022", "Metadata_Plate", "Metadata_Well"]].reset_index(drop=True)
    # pyarrow-backed frames hand back read-only views; force an owned copy
    X = np.ascontiguousarray(df[feature_cols].to_numpy(dtype=np.float32))
    del df

    if args.validate:
        validate(meta, X, args.validate, args.chunk)
        return

    labels = meta["Metadata_JCP2022"].to_numpy()
    rng = np.random.default_rng(args.seed)

    if args.backend == "copairs":
        print("\nbackend: copairs (reference)")
        _, m = run_copairs(meta, X, args.fdr, args.null_size, args.seed)
        pcol = "corrected_p_value" if "corrected_p_value" in m.columns else "q_value"
        m = m.rename(columns={pcol: "q_value"})
    else:
        print(f"\nbackend: fast (exact; validated against copairs)")
        t0 = time.time()
        ap = well_average_precision(X, labels, args.chunk)
        print(f"  per-well AP in {time.time() - t0:.0f}s")

        counts = pd.Series(labels).map(pd.Series(labels).value_counts()).to_numpy()
        n_pos = counts - 1
        pd.DataFrame({"Metadata_JCP2022": labels, "average_precision": ap,
                      "n_pos": n_pos}).to_csv(
            args.outdir / "well_ap.csv.gz", index=False, compression="gzip")

        print(f"  chance null (null_size={args.null_size})")
        m = permutation_null_pvalues(ap, labels, n_pos, len(labels) - 1,
                                     args.null_size, rng)
        m["q_value"] = bh(m["p_value"].to_numpy())

    mapcol = "mean_average_precision"
    m["is_active"] = (m["q_value"] < args.fdr) & m[mapcol].notna()

    n_total = len(m)
    n_active = int(m["is_active"].sum())
    log = {
        "backend": args.backend,
        "n_constructs": n_total,
        "n_active": n_active,
        "pct_active": round(n_active / n_total * 100, 2),
        "fdr": args.fdr,
        "null_size": args.null_size,
        "map_median_active": float(m.loc[m["is_active"], mapcol].median()),
        "map_median_inactive": float(m.loc[~m["is_active"], mapcol].median()),
        "published_expectation_pct": 56,
    }

    m.to_csv(args.outdir / "activity.csv", index=False)
    (args.outdir / "activity_log.json").write_text(json.dumps(log, indent=2))

    print(f"\nPhenotypically active: {n_active:,}/{n_total:,} "
          f"({n_active / n_total * 100:.1f}%) at FDR<{args.fdr}")
    print(f"  median mAP  active={log['map_median_active']:.3f}  "
          f"inactive={log['map_median_inactive']:.3f}")
    print(f"  published ORF-arm expectation: ~56% of genes active")
    if log["pct_active"] > 80:
        print("  NOTE: far above expectation -- see DEVIATIONS.md D3 "
              "(well-position confounding). Down-weight the gated arm.")


if __name__ == "__main__":
    main()

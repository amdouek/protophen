#!/usr/bin/env python
"""
Stage 17: apply the winning competence instrument to de novo designs (A/C2, C0).

C2 fixed the rule: no instrument touches a de novo design unless it beats the
`constant` floor on the class-absent regime. The benchmark's outcome:

    class        rho 0.0842   p = 0.0048 vs constant   PASSES
    combined     rho 0.1008   p = 0.0046 vs constant   PASSES
    nn_distance  rho 0.0246   p = 0.39                 FAILS
    length       rho 0.0150   p = 0.65                 FAILS

`combined` scores highest, but C2's tie-break -- "ties within 0.02 go to the
simpler instrument" -- applies, since 0.1008 - 0.0842 = 0.0166. The instrument
carried forward is therefore `class`.

Two bounds travel with every number this produces, both fixed before it ran:

  * **ToxSynFilter is excluded.** C0 demoted it to a negative control because
    its designs (20-38 aa) are shorter than every ORF construct. Its k-NN class
    assignment then independently collapsed (96.7% nucleus, against a 48%
    maximum anywhere in ORF data). Two unrelated checks agree, so no estimate
    is issued for it.
  * **Bits-to-Binders is extreme-tail.** 80 aa sits at the 1.13th percentile of
    the ORF cohort. Estimates are issued, flagged, and should not be read as
    interpolation.

De novo class assignments are binarised at the prevalence-matched thresholds
fitted on ORF constructs, so the instrument sees the same kind of feature vector
it was trained on rather than continuous neighbour shares.

Outputs (to --outdir): denovo_competence.csv, denovo_estimate_log.json

Run:
    python scripts/17_denovo_estimate.py --results studies/orf_feasibility/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]
EXCLUDED = {"ToxSynFilter"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--outdir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    R = args.results
    out = args.outdir or (R / "denovo")
    out.mkdir(parents=True, exist_ok=True)

    bench = pd.read_csv(R / "competence" / "competence_benchmark.csv")
    dec = bench[bench.regime == "class_absent"].set_index("instrument")
    const_rho = float(dec.loc["constant", "spearman"])
    passing = dec[(dec.spearman > const_rho) & (dec.index != "constant")
                  & (dec.p_vs_constant < 0.05)]
    if passing.empty:
        raise SystemExit("no instrument beat the floor; C2 forbids a de novo estimate")
    best = passing.spearman.idxmax()
    simpler = {"class": 1, "length": 1, "nn_distance": 1, "combined": 2}
    rivals = passing[passing.spearman >= passing.spearman.max() - 0.02]
    chosen = min(rivals.index, key=lambda i: (simpler.get(i, 9), -rivals.loc[i, "spearman"]))
    print(f"instruments passing the floor: {sorted(passing.index)}")
    print(f"highest rho: {best} ({passing.spearman.max():.4f}); "
          f"after C2 tie-break -> {chosen}\n")

    # ---- fit the chosen instrument on the class-absent regime ----
    loco = pd.read_csv(R / "generalisation" / "loco_per_construct.csv.gz")
    loco = loco[loco.condition == "class_removed"]
    ann = pd.read_csv(R / "annotation" / "annotations.csv").set_index("Metadata_JCP2022")
    ann = ann[ann.has_go.astype(bool)]
    fit = loco.set_index("Metadata_JCP2022").join(ann[CLASSES], how="inner")
    Xf = fit[CLASSES].to_numpy(float)
    yf = fit["rank_pct"].to_numpy(float)
    model = RidgeCV(alphas=[0.01, 0.1, 1, 10, 100]).fit(Xf, yf)
    print(f"fitted on {len(fit):,} class-absent observations")

    # ---- binarise de novo class scores at ORF prevalence-matched thresholds ----
    val = pd.read_csv(R / "binning" / "binning_validation.csv").set_index("class")
    sc = pd.read_csv(R / "binning" / "denovo_class_scores.csv")
    sc = sc[~sc.cohort.isin(EXCLUDED)].reset_index(drop=True)
    print(f"cohorts estimated: {sorted(sc.cohort.unique())}  (excluded: {sorted(EXCLUDED)})")

    B = np.zeros((len(sc), len(CLASSES)))
    thr = {}
    for j, c in enumerate(CLASSES):
        t = float(np.quantile(sc[c].to_numpy(), 1 - float(val.loc[c, "prevalence"])))
        thr[c] = round(t, 4)
        B[:, j] = (sc[c].to_numpy() >= t).astype(float)

    sc["pred_rank_pct"] = model.predict(B)
    sc["pred_advantage"] = 0.5 - sc["pred_rank_pct"]
    sc["in_length_support"] = False      # 80 aa = ORF 1.13th percentile
    sc["n_classes_assigned"] = B.sum(axis=1).astype(int)

    # reference points measured earlier in this study
    ref = {
        "orf_whole_library_homology": 0.1090,
        "orf_class_absent_mean": float(0.5 - fit["rank_pct"].mean()),
    }
    sc.to_csv(out / "denovo_competence.csv", index=False)

    print(f"\npredicted retrieval advantage over chance (0.500 - rank percentile):")
    print(f"  ORF whole library, homology split : {ref['orf_whole_library_homology']:.4f}")
    print(f"  ORF constructs, class absent      : {ref['orf_class_absent_mean']:.4f}")
    for c, g in sc.groupby("cohort"):
        print(f"  {c:33}: {g.pred_advantage.mean():.4f}  "
              f"(sd {g.pred_advantage.std():.4f}, n={len(g):,})")

    spread = float(sc.pred_advantage.max() - sc.pred_advantage.min())
    log = {
        "instrument": chosen,
        "instrument_spearman_class_absent": float(dec.loc[chosen, "spearman"]),
        "thresholds": thr, "reference": ref,
        "excluded_cohorts": sorted(EXCLUDED),
        "n_estimated": int(len(sc)),
        "pred_advantage_mean": {c: round(float(g.pred_advantage.mean()), 4)
                                for c, g in sc.groupby("cohort")},
        "pred_advantage_spread": round(spread, 4),
        "caveat": ("rho = 0.084 on the deciding regime: the instrument clears "
                   "the floor but explains well under 1% of rank variance. "
                   "These are weak priors, not predictions."),
    }
    (out / "denovo_estimate_log.json").write_text(json.dumps(log, indent=2))
    print(f"\ntotal spread of per-design estimates: {spread:.4f} "
          f"(for scale, the ORF class-absent mean is {ref['orf_class_absent_mean']:.4f})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

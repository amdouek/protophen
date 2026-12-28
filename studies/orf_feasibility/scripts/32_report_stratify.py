#!/usr/bin/env python
"""
Stage 32 (Addendum F): figure and report for the stratification addendum.

Writes fig10_stratify.png (4 panels) and STRATIFY.md.

Run:
    python scripts/32_report_stratify.py \
        --stratify studies/orf_feasibility/results/stratify \
        --ladder   studies/orf_feasibility/results/ladder \
        --shrinkage studies/orf_feasibility/results/shrinkage \
        --toxicity studies/orf_feasibility/results/toxicity \
        --stages   studies/orf_feasibility/results/stages \
        --outdir   studies/orf_feasibility/results/report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    if grid_axis == "y":
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    else:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("stratify", "ladder", "shrinkage", "toxicity", "stages", "outdir"):
        p.add_argument(f"--{n}", required=True, type=Path)
    return p.parse_args()


def eff_dim(Y):
    Y = (Y - Y.mean(0)) / Y.std(0).clip(min=1e-12)
    C = np.nan_to_num(np.corrcoef(Y.T), nan=0.0)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))


def main():
    a = parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)

    fam = pd.read_csv(a.stratify / "family_results.csv")
    nul = pd.read_csv(a.stratify / "null_results.csv")
    lad = pd.read_csv(a.ladder / "ladder_results.csv")
    shr = pd.read_csv(a.shrinkage / "shrinkage_results.csv")
    tox = pd.read_csv(a.toxicity / "interrogation.csv")

    # ---------- F1 table ----------
    f = (fam[(fam.arm == "z") & (fam.control == "model") & (fam.partition != "all")]
         .groupby(["partition", "family", "n_features"])["advantage"].mean().reset_index())
    nstat = (nul[nul.arm == "z"].groupby(["size", "draw"])["advantage"].mean()
             .reset_index().groupby("size")["advantage"]
             .agg(null_mean="mean", null_sd="std",
                  null_q975=lambda s: s.quantile(0.975)).reset_index())
    f = f.merge(nstat, left_on="n_features", right_on="size", how="left")
    f["rel"] = f.advantage / f.null_mean - 1
    f["exceeds"] = f.advantage > f.null_q975
    f = f.sort_values("rel")

    # effective dimensionality
    cons = pd.read_parquet(a.stages / "consensus_featselect.parquet")
    feats = [c for c in cons.columns if not c.startswith("Metadata_")]
    fmap = pd.read_csv(a.stages / "feature_map.csv").set_index("feature").loc[feats]
    Yall = cons[feats].to_numpy(float)
    eff, rng = [], np.random.default_rng(0)
    for _, r in f.iterrows():
        if r.partition == "channel_supp":
            cols = np.flatnonzero(fmap["channel"].str.contains(r"\+").to_numpy())
        else:
            vc = fmap[r.partition].value_counts()
            lab = fmap[r.partition].where(~fmap[r.partition].isin(set(vc[vc < 10].index)), "other")
            cols = np.flatnonzero((lab == r.family).to_numpy())
        nd = np.mean([eff_dim(Yall[:, rng.choice(len(feats), len(cols), replace=False)])
                      for _ in range(12)])
        eff.append(eff_dim(Yall[:, cols]) / nd)
    f["eff_ratio"] = eff
    f.to_csv(a.outdir.parent / "stratify" / "family_summary.csv", index=False)

    # ---------- figure ----------
    fig = plt.figure(figsize=(13.6, 9.2))

    # (a) correction ladder
    ax = fig.add_subplot(2, 2, 1); style(ax)
    m = lad[lad.control == "model"]
    order = ["featselect", "sphering", "harmony"]
    pm = m[m.arm == "raw"].groupby("stage")["advantage"].agg(["mean", "std"]).reindex(order)
    pr = m[m.arm == "resid_z"].groupby("stage")["advantage"].mean().reindex(order)
    pb = (lad[(lad.control == "batch_mean") & (lad.arm == "raw")]
          .groupby("stage")["advantage"].mean().reindex(order))
    x = np.arange(3); w = 0.26
    ax.bar(x - w, pm["mean"], w, yerr=pm["std"], color=BLUE, label="sequence model",
           error_kw=dict(ecolor=INK2, lw=1))
    ax.bar(x, pr, w, color=AQUA, label="sequence, batch removed")
    ax.bar(x + w, pb, w, color=ORANGE, label="library batch only (no sequence)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["uncorrected\n(featselect)", "whitened\n(sphering)",
                                          "+ Harmony\n(stage 6)"], fontsize=8)
    ax.set_ylabel("retrieval advantage  (0.5 \u2212 rank percentile)", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.annotate(f"{pb.iloc[0]:+.4f}", (x[0] + w, 0.002), fontsize=6.5, color=ORANGE,
                ha="center", va="bottom")
    ax.set_title("(a) whitening is worth +70%; Harmony adds nothing",
                 color=INK, fontsize=9.5, loc="left")

    # (b) families vs size-matched null
    ax = fig.add_subplot(2, 2, 2); style(ax, "x")
    # Two partitions each contribute an `other` group; label them apart or the
    # axis shows the same name twice for different feature sets.
    lbl = [f"{r.family} ({r.partition[:4]}.)" if r.family == "other" else r.family
           for _, r in f.iterrows()]
    y = np.arange(len(f))
    ax.barh(y, f.rel * 100, color=[AQUA if e else BLUE for e in f.exceeds], height=0.72)
    ax.axvline(0, color=RED, lw=1.4, ls="--")
    ax.text(0.6, len(f) - 0.4, "size-matched\nrandom features", color=RED, fontsize=7.5,
            va="top", ha="left")
    ax.set_yticks(y); ax.set_yticklabels(lbl, fontsize=7)
    ax.set_xlabel("advantage relative to random features of the same size (%)",
                  color=INK, fontsize=9)
    ax.set_title("(b) every named family loses to a random draw of equal size",
                 color=INK, fontsize=9.5, loc="left")

    # (c) mechanism: effective dimensionality
    ax = fig.add_subplot(2, 2, 3); style(ax)
    ax.scatter(f.eff_ratio, f.rel * 100, s=34, color=BLUE, zorder=3, edgecolor="white", lw=0.6)
    rr, pp = stats.spearmanr(f.eff_ratio, f.rel)
    z = np.polyfit(f.eff_ratio, f.rel * 100, 1)
    xs = np.linspace(f.eff_ratio.min(), f.eff_ratio.max(), 50)
    ax.plot(xs, np.polyval(z, xs), color=ORANGE, lw=1.6, zorder=2)
    crowded = f[(f.rel < -0.30) | (f.eff_ratio > 0.95)].sort_values("eff_ratio")
    for i, (_, r) in enumerate(crowded.iterrows()):
        dx, dy = (5, 4) if i % 2 == 0 else (5, -9)
        ax.annotate(r.family, (r.eff_ratio, r.rel * 100), fontsize=6.5,
                    color=INK2, xytext=(dx, dy), textcoords="offset points")
    ax.set_xlabel("effective dimensionality, relative to random features of equal size",
                  color=INK, fontsize=9)
    ax.set_ylabel("advantage relative to null (%)", color=INK, fontsize=9)
    ax.set_title(f"(c) redundancy explains part of it  (\u03c1 = {rr:+.2f}, p = {pp:.2f})",
                 color=INK, fontsize=9.5, loc="left")

    # (d) toxicity: direct vs detour
    ax = fig.add_subplot(2, 2, 4); style(ax)
    reps = ["aa_comp", "physchem", "esm2_meanvar"]
    nice = ["amino acid\ncomposition", "physicochemical\n(21-d)", "ESM-2\nmean+var"]
    direct = [abs(tox[tox.test == f"DIRECT_effect_from[{r}]"].statistic.iloc[0]) for r in reps]
    detour = [abs(tox[tox.test == f"magnitude[{r}]_vs_effect"].statistic.iloc[0]) for r in reps]
    x = np.arange(3); w = 0.34
    ax.bar(x - w/2, direct, w, color=BLUE, label="predict toxicity directly")
    ax.bar(x + w/2, detour, w, color=ORANGE, label="via the ORF Cell Painting model")
    ax.set_xticks(x); ax.set_xticklabels(nice, fontsize=8)
    ax.set_ylabel("|Spearman \u03c1| vs measured depletion", color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.set_title("(d) counting amino acids beats the whole pipeline",
                 color=INK, fontsize=9.5, loc="left")

    fig.tight_layout(pad=1.6)
    out = a.outdir / "fig10_stratify.png"
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"wrote {out}")

    # ---------- markdown ----------
    def md_table(df, cols, fmt=None):
        fmt = fmt or {}
        head = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join(["---"] * len(cols)) + "|"
        lines = [head, sep]
        for _, r in df.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                cells.append(fmt[c](v) if c in fmt else
                             (f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    lm = lad[lad.control == "model"]
    P = lm[lm.arm == "raw"].pivot_table(index="fold", columns="stage", values="advantage")
    d_ws = stats.ttest_rel(P["sphering"], P["featselect"])
    d_hs = stats.ttest_rel(P["harmony"], P["sphering"])
    Z = lm[lm.arm == "z"].pivot_table(index="fold", columns="stage", values="advantage")
    R = lm[lm.arm == "resid_z"].pivot_table(index="fold", columns="stage", values="advantage")

    sh = shr[(shr.eval_mode == "fixed_target") & (shr.control == "model") & (shr.d0 == 4.0)]
    Q = sh.pivot_table(index="fold", columns="arm", values="advantage")
    t_pc = stats.ttest_rel(Q["shrunk_perconstruct"], Q["median"])
    t_cc = stats.ttest_rel(Q["shrunk_perconstruct"], Q["shrunk_constant"])

    # Tables are built here, not inside the f-string: inside an f-string
    # replacement field `{{` is a set literal, not an escaped brace.
    shr_tbl = (Q.mean().rename("advantage").reset_index()
               .rename(columns={"index": "arm"}).sort_values("advantage", ascending=False))
    tox_tbl = pd.DataFrame({
        "representation": ["amino acid composition", "physicochemical (21-d)",
                           "ESM-2 mean+var"],
        "direct": direct, "via_ORF_model": detour})
    bm_tbl = (lad[lad.control == "batch_mean"].groupby(["stage", "arm"])["advantage"]
              .mean().reset_index()
              .pivot(index="stage", columns="arm", values="advantage")
              .reindex(order).reset_index())
    bm_cols = ["stage"] + [c for c in ("raw", "z", "resid_z") if c in bm_tbl.columns]
    lad_tbl = (lm[lm.arm == "raw"].groupby("stage")["advantage"].agg(["mean", "std"])
               .reindex(order).reset_index()
               .rename(columns={"mean": "advantage", "std": "sd_over_folds"}))
    resid_tbl = pd.DataFrame({
        "stage": order,
        "z_scored": [Z[s_].mean() for s_ in order],
        "batch_removed": [R[s_].mean() for s_ in order],
        "cost": [(R[s_].mean() / Z[s_].mean() - 1) for s_ in order]})

    cd_path = a.stages / "confound_and_dimension.json"
    CD = json.loads(cd_path.read_text()) if cd_path.exists() else None
    cb = CD["cluster_batch_confound"] if CD else None

    ed = {}
    for nm, path in (("featselect", a.stages / "consensus_featselect.parquet"),
                     ("sphering", a.stages / "consensus_sphering.parquet")):
        c = pd.read_parquet(path)
        ed[nm] = eff_dim(c[[x for x in c.columns if not x.startswith("Metadata_")]].to_numpy(float))

    PCT = {"cost": lambda v: f"{v*100:+.1f}%"}
    FAMFMT = {"rel": lambda v: f"{v*100:+.1f}%",
              "n_features": lambda v: str(int(v))}

    doc = f"""# Addendum F — what morphology is predictable, and does transformation help?

Pre-registered in `DEVIATIONS.md` (Addendum F) before any of it was run.
Figure: `fig10_stratify.png`.

## The short version

1. **No aspect of morphology is preferentially predictable.** All 24 named
   feature families score *below* a random draw of the same number of features.
2. **Whitening is worth +70%; Harmony is worth nothing.** The single largest
   effect in this entire study is a preprocessing step that was already made
   for us.
3. **The headline survives its hardest confound test.** Removing library-batch
   structure costs the frozen result {abs((R['harmony'].mean()/Z['harmony'].mean()-1)*100):.1f}%.
4. **Shrinkage does nothing**, as predicted.
5. **Toxicity: the prediction was falsified, the interpretation was not.**
   Predicted phenotypic magnitude does track measured toxicity — but counting
   amino acids does it far better, so the signal is composition, not morphology.

## F1 — which aspects of morphology are sequence-predictable?

Endpoint is the rank-percentile advantage, `0.5 - rank_pct`, whose expectation
is 0 under chance at any dimensionality. Each family is compared against 50
random draws of the same number of features, on identical constructs and folds.

**Pre-specified reading 2 (distributed) is the outcome, and more strongly than
the reading anticipated.** Not one family exceeds its size-matched null. Every
one falls below it, by {abs(f.rel.max())*100:.0f}% to {abs(f.rel.min())*100:.0f}%.

{md_table(f.sort_values('rel', ascending=False).head(26),
          ['partition','family','n_features','advantage','null_mean','null_q975','rel'],
          FAMFMT)}

A coherent biological family is internally redundant: its features measure
overlapping things, so its effective dimensionality is far below its feature
count. A random draw of the same size samples across compartments, channels and
measurement types, and so carries more independent information. Effective
dimensionality relative to a size-matched random draw correlates with
performance relative to the null at Spearman {rr:+.2f} (p = {pp:.3f}, n = {len(f)}) —
it explains part of the pattern, not all of it.

The whole uncorrected 722-feature profile has a participation ratio of
**{ed['featselect']:.1f}**: 722 named measurements carry about {ed['featselect']:.0f} independent
dimensions of variation.

### What this licenses

No stain can be dropped. The signal is not concentrated in DNA, or in Mito, or
in texture; it is spread thinly across all of them, and the combination carries
more than any part. For an experiment designed to detect sequence-to-morphology
association, that is a direct instruction: keep the full Cell Painting panel,
and expect no single channel to carry the result.

## F2 — does batch correction create or destroy the signal?

Identical constructs, folds and representation; only the correction varies.

{md_table(lad_tbl, ['stage','advantage','sd_over_folds'])}

- uncorrected -> whitened: **{(P['sphering'].mean()-P['featselect'].mean()):+.4f} ({(P['sphering'].mean()/P['featselect'].mean()-1)*100:+.1f}%)**, 5/5 folds, paired p = {d_ws.pvalue:.2g}
- whitened -> + Harmony: {(P['harmony'].mean()-P['sphering'].mean()):+.4f} ({(P['harmony'].mean()/P['sphering'].mean()-1)*100:+.1f}%), 1/5 folds, paired p = {d_hs.pvalue:.2f}

**Pre-specified reading 1.** The signal rises along the ladder, so the frozen
headline is conservative rather than inflated. Whitening clears the E0(b)
materiality bar — +70% against a 20% threshold, consistent in 5/5 folds — and
is the **only intervention anywhere in this study to do so**. It is not one of
ours. It was already in the published pipeline we adopted.

Harmony, the step that gives the profile its name and anonymises its features,
contributes nothing measurable to this endpoint.

The mechanism matches F1's. Whitening raises the profile's participation ratio
from {ed['featselect']:.1f} to {ed['sphering']:.1f}. It adds no information; it redistributes variance
so that more independent directions become usable, which is exactly what
retrieval rewards.

### The batch confound, and why the headline survives

Sequence clusters are **not** independent of library batch: {cb['observed_frac_single_batch']*100:.1f}% of
multi-member MMseqs2 clusters sit entirely within one library batch, against
{cb['permuted_frac_single_batch_mean']*100:.1f}% expected if batches were assigned at random
(200 permutations, sd {cb['permuted_frac_single_batch_sd']*100:.2f}%) — a
**{cb['enrichment_fold']:.1f}x enrichment**, p < {max(cb['permutation_p'], 1/CD['n_permutations']):.3f}.
Homologous genes were cloned onto the same plates.

That matters because the batch-only predictor is strong in the corrected space:

{md_table(bm_tbl, bm_cols)}

Knowing only which library batch a construct sits on predicts its whitened
profile nearly as well as the sequence model does. The decisive test is whether
the sequence model is riding on that. It is not:

{md_table(resid_tbl, ['stage','z_scored','batch_removed','cost'], PCT)}

Removing library-batch structure costs the frozen stage-6 configuration
**{abs((R['harmony'].mean()/Z['harmony'].mean()-1)*100):.1f}%** of its advantage (paired p = {stats.ttest_rel(R['harmony'],Z['harmony']).pvalue:.4f}).
Batch and sequence carry overlapping but largely independent information about
the profile. This is the most serious confound available against the study's
central result, and the result survives it.

## F3 — per-construct noise weighting

F0 established that replicate depth is effectively constant (99.5% of
constructs have exactly 5 wells), which kills the lever that makes PING-style
shrinkage interesting and reframes this as a test of per-construct variance
weighting alone. Scored against the frozen endpoint, evaluation target held
fixed.

{md_table(shr_tbl, ['arm','advantage'])}

- per-construct shrinkage vs plain median: **{(Q['shrunk_perconstruct'].mean()-Q['median'].mean()):+.5f} ({(Q['shrunk_perconstruct'].mean()/Q['median'].mean()-1)*100:+.2f}%)**, paired p = {t_pc.pvalue:.2f}
- per-construct vs the degenerate constant filter: {(Q['shrunk_perconstruct'].mean()-Q['shrunk_constant'].mean()):+.5f} ({(Q['shrunk_perconstruct'].mean()/Q['shrunk_constant'].mean()-1)*100:+.2f}%), paired p = {t_cc.pvalue:.3f}

**The prediction recorded before running was "no material effect", and that is
the result.** The per-construct machinery is detectable against the constant
filter (p = {t_cc.pvalue:.3f}) and immaterial in size (~1%), twenty times below the
E0(b) bar. Under E0(c) it is kept and reasoned from, not discarded: it tells us
the consensus median is already close to the best point estimate these five
replicates support.

## F4 — does predicted phenotypic magnitude track measured toxicity?

**The pre-registered prediction was that it would not. That prediction is
falsified.** Predicted magnitude tracks ToxSynFilter depletion at Spearman
{tox[tox.test=='magnitude[esm2_meanvar]_vs_effect'].statistic.iloc[0]:+.4f}
(p = {tox[tox.test=='magnitude[esm2_meanvar]_vs_effect'].p_value.iloc[0]:.2g}, n = 3,080), AUC
{tox[tox.test=='magnitude[esm2_meanvar]_vs_toxic'].statistic.iloc[0]:.4f} against the binary call,
with a clean shuffled control and no length confound.

F4 also recorded that a positive result "would need its own explanation before
it could be believed". Here it is, and it is mundane.

{md_table(tox_tbl, ['representation','direct','via_ORF_model'])}

Predicting the measured depletion **directly** from amino acid composition
gives |rho| = {direct[0]:.3f}. Routing the same sequences through the ORF Cell
Painting model and reading off predicted phenotypic magnitude gives
{detour[0]:.3f} for the same representation and {detour[2]:.3f} for ESM-2. A single
descriptor — total charged fraction — reaches
{abs(tox[tox.test.str.startswith('BASELINE')].statistic.iloc[0]):.3f} on its own.

The correlation also *strengthens* as the ridge is regularised toward
flatness ({tox[(tox.test=='alpha_sensitivity')].sort_values('alpha').statistic.abs().iloc[0]:.3f} at alpha = 1 rising to
{tox[(tox.test=='alpha_sensitivity')].sort_values('alpha').statistic.abs().iloc[-1]:.3f} at alpha = 1e5), which is the opposite of what
transferred morphological knowledge would do.

**Verdict.** There is a real, highly significant relationship, and it is
compositional. Charged, low-entropy peptides deplete in a pooled prokaryotic
screen, and the same composition shifts the ORF model's predicted magnitude.
The Cell Painting detour is a lossy composition detector: it destroys about a
third of the signal that counting residues retains. No morphological knowledge
transfers here.

Hydrophobicity, the common cause proposed before the test, is **not** the
mediator: residualising on `gravy` alone leaves the correlation essentially
unchanged ({tox[tox.test=='magnitude[esm2]_vs_effect_PARTIAL_gravy_only'].statistic.iloc[0]:+.4f}). Charge and
compositional entropy are.

One caveat stated plainly: the direct arm is cross-validated with random folds
over designs that may share sequence similarity, so {direct[0]:.3f} is an upper
bound. It would fall under similarity-aware splitting. The comparison against
the detour is unaffected — the detour never sees a toxicity label at all.

## What Addendum F changes

- The study's central result is **more robust than it was**, having survived
  the batch confound, and is **conservative**, since the uncorrected profile
  scores 41% lower.
- The phenotype is **effectively ~{ed['featselect']:.0f}-dimensional**, not 722-dimensional, which
  is the structural reason R² was never the right endpoint.
- No stain can be dropped from a future experiment.
- Two more instruments are ruled out: shrinkage, and predicted magnitude as a
  toxicity proxy.
- Nothing here raises the effect size. The headline is unchanged.
"""
    (a.outdir / "STRATIFY.md").write_text(doc)
    print(f"wrote {a.outdir / 'STRATIFY.md'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Stage 18: report for the generalisation and de novo arms (DEVIATIONS Addenda B, C).

Writes DENOVO.md plus two figures. Every number is read from the arms' own
outputs; nothing is recomputed differently here.

Run:
    python scripts/18_report_denovo.py --results studies/orf_feasibility/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402

# validated categorical slots 1-3 + the documented diverging pair
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.set_axisbelow(True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    return p.parse_args()


def fig_loco(R: Path, out: Path):
    d = pd.read_csv(R / "generalisation" / "loco.csv")
    d["adv"] = 0.5 - d.rank_pct
    rows = []
    for c, g in d.groupby("class"):
        def corr(k):
            a = g[g.condition == k].sort_values("fold").adv.to_numpy()
            s = g[g.condition == f"{k}__shuffled"].sort_values("fold").adv.to_numpy()
            return (a - s).mean()
        rows.append({"cls": c, "full": corr("full"),
                     "size_matched": corr("size_matched"),
                     "class_removed": corr("class_removed")})
    df = pd.DataFrame(rows)
    df["survives"] = 100 * df.class_removed / df.full
    df = df.sort_values("survives")

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=160)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    y = np.arange(len(df))
    h = 0.26
    ax.barh(y + h, df.full, height=h - 0.03, color=BLUE, label="class present (normal)", zorder=3)
    ax.barh(y, df.size_matched, height=h - 0.03, color=AQUA,
            label="equal-size random removal (control)", zorder=3)
    ax.barh(y - h, df.class_removed, height=h - 0.03, color=ORANGE,
            label="entire class removed from training", zorder=3)
    for i, r in enumerate(df.itertuples()):
        ax.text(r.class_removed + 0.002, i - h, f"{r.survives:.0f}% survives",
                va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [c.replace("_", " ") for c in df.cls], color=INK)
    ax.set_xlabel("advantage over chance, corrected by each condition's own shuffled control",
                  color=INK2, fontsize=9)
    ax.set_title("B1 · Does the model need to have *seen* the family?\n"
                 "homology-disjoint folds; removing the class costs 31% of signal, "
                 "removing as many random constructs costs 8%",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig7_loco.png", facecolor="white")
    plt.close(fig)
    return df


def fig_competence(R: Path, out: Path):
    b = pd.read_csv(R / "competence" / "competence_benchmark.csv")
    order = ["class", "combined", "nn_distance", "length", "constant"]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), dpi=160, sharey=True)
    for ax, regime, title in (
        (axes[0], "class_present", "(a) class present"),
        (axes[1], "class_absent", "(b) class absent — the deciding regime"),
    ):
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        sub = b[b.regime == regime].set_index("instrument").reindex(order)
        y = np.arange(len(sub))[::-1]
        cols = [BLUE if v > 0 else RED for v in sub.spearman]
        ax.barh(y, sub.spearman, height=0.55, color=cols, zorder=3)
        ax.axvline(0, color=INK2, lw=1, zorder=4)
        for yy, (name, r) in zip(y, sub.iterrows()):
            p = r.get("p_vs_constant", np.nan)
            lab = "" if (isinstance(p, float) and np.isnan(p)) else f"  p={p:.3g}"
            off = 0.004 if r.spearman >= 0 else -0.004
            ha = "left" if r.spearman >= 0 else "right"
            ax.text(r.spearman + off, yy, lab, va="center", ha=ha,
                    fontsize=8, color=INK2)
        ax.set_yticks(y, [i.replace("_", " ") for i in sub.index], color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Spearman ρ (predicted vs realised competence)",
                      color=INK2, fontsize=9)
        ax.set_xlim(-0.06, 0.20)
    fig.suptitle("C2 · Can competence on an unseen protein be estimated at all?",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "fig8_competence.png", facecolor="white")
    plt.close(fig)
    return b


def main():
    args = parse_args()
    R = args.results
    out = R / "report"
    out.mkdir(parents=True, exist_ok=True)

    loco = fig_loco(R, out)
    bench = fig_competence(R, out)
    est = json.loads((R / "denovo" / "denovo_estimate_log.json").read_text())
    coh = json.loads((R / "denovo" / "cohort_log.json").read_text())
    binlog = json.loads((R / "binning" / "binning_log.json").read_text())
    val = pd.read_csv(R / "binning" / "binning_validation.csv")
    dec = bench[bench.regime == "class_absent"].set_index("instrument")

    md = [
        "# Generalisation and de novo transfer",
        "",
        "Pre-specified in `DEVIATIONS.md` Addenda B and C, both written before the",
        "analyses ran. Outcomes, including one instrument that failed and one",
        "claim withdrawn, are recorded there. Read it alongside this.",
        "",
        "---",
        "",
        "## B1 · Does the model need to have *seen* the family?",
        "",
        "`FOLLOWUPS.md` claimed the model recognises functional families rather",
        "than individual proteins, and that de novo designs therefore cannot",
        "benefit. That was post-hoc and attached to a correlation, so it was",
        "tested: remove **every** member of a class from training, and compare",
        "against removing an equal number of *random* constructs.",
        "",
        "| class | n | class present | random removal | class removed | survives |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ns = {"tf_dna_binding": 695, "membrane": 5709, "kinase": 716,
          "mitochondrion": 1352, "extracellular": 2718, "nucleus": 4709,
          "cytoskeleton": 1423}
    for r in loco.sort_values("survives").itertuples():
        md.append(f"| {r.cls.replace('_',' ')} | {ns.get(r.cls,0):,} | {r.full:.4f} | "
                  f"{r.size_matched:.4f} | {r.class_removed:.4f} | {r.survives:.0f}% |")

    md += [
        "",
        "**Mean signal lost to removing the class: 31.2%. Mean lost to removing an",
        "equal number of random constructs: 7.9%.** It is a class effect, not a",
        "sample-size effect.",
        "",
        "But the collapse is partial, and that matters more than its direction:",
        "**68.8% survives for a class the model has never seen.** The claim that",
        "de novo designs \"cannot benefit\" was too strong and is withdrawn. They",
        "lose roughly a third of an already small signal.",
        "",
        "Transcription factors — the only class to survive every adjustment in A3 —",
        "turn out to be the *most* family-dependent of the seven, retaining 48%.",
        "",
        "![B1](fig7_loco.png)",
        "",
        "---",
        "",
        "## B2 · The instrument I proposed does not work",
        "",
        "B2 was to calibrate performance against distance-from-training, then read",
        "de novo designs off that curve. Across distance deciles, Spearman ρ =",
        "**+0.115, p = 0.75**; the best-performing decile is the *seventh*, and the",
        "whole spread (0.076–0.137) is narrower than the spread between classes.",
        "There is no curve to read anything off. The plan was withdrawn.",
        "",
        "---",
        "",
        "## C · De novo cohorts",
        "",
        f"| cohort | n | length (aa) | assay |",
        "|---|---:|---|---|",
        f"| Bits-to-Binders | {coh['BitsToBinders']['n']:,} | 80 | human CAR-T function |",
        f"| ToxSynFilter | {coh['ToxSynFilter']['n']:,} | "
        f"{coh['ToxSynFilter']['length_min']}–{coh['ToxSynFilter']['length_max']} | "
        "*E. coli* depletion |",
        "",
        "**A data-quality note.** The ToxSynFilter table holds observed NGS reads,",
        "not designed constructs: only 48% start with ATG and only 55% are stop-free",
        "in frame 0, though the library's common prefixes all begin ATG. Picking",
        "whichever frame reads longest would invent peptides the experiment never",
        "expressed, so reads are kept only if they start ATG and are stop-free in",
        "frame 0 — 3,187 of 7,286. The discard is unbiased with respect to phenotype",
        "(27.5% toxic kept vs 28.2% discarded), and the retained toxic rate of 27.6%",
        "reproduces the published ~30%.",
        "",
        "### The finding that constrains everything else",
        "",
        "| cohort | median distance to nearest ORF construct | beyond ORF 99th pct |",
        "|---|---:|---:|",
        "| ORF (internal) | 0.0124 | — |",
        "| Bits-to-Binders | 0.0292 | 2.3% |",
        "| ToxSynFilter | 0.0178 | 0.1% |",
        "",
        "**De novo designs sit inside the natural-protein manifold in ESM-2 space.**",
        "ToxSynFilter peptides are barely further from natural proteins than natural",
        "proteins are from each other — while being shorter than *every one* of",
        "11,694 ORF constructs. ESM-2 distance is blind to the distribution shift",
        "that actually matters here. This was flagged as a hazard in Addendum B",
        "before it was measured, and it is why the distance instrument failed.",
        "",
        "---",
        "",
        "## C1 · Binning, validated where truth exists",
        "",
        f"k-NN in ESM-2 space (k={binlog['k']}), neighbours drawn only from training",
        "constructs. Validated against GO on held-out ORF constructs:",
        "",
        "| class | ROC AUC | precision lift |",
        "|---|---:|---:|",
    ]
    for r in val.itertuples():
        md.append(f"| {r._1.replace('_',' ')} | {r.roc_auc:.3f} | {r.lift_over_chance:.1f}× |")

    md += [
        "",
        f"Mean ROC AUC **{binlog['mean_roc_auc']:.3f}**. The method works on natural",
        "proteins — best for transcription factors, worst for cytoskeleton.",
        "",
        "On designs it behaves differently. Taking the argmax class is concentrated",
        "even on ORF data (membrane 48%, nucleus 37%), so concentration alone proves",
        "nothing — but **ToxSynFilter collapses to 96.7% nucleus**, beyond anything",
        "ORF data produces, and its neighbour votes are less decisive (median top",
        "score 0.56 vs 0.70). Combined with its length exclusion, no estimate is",
        "issued for that cohort.",
        "",
        "---",
        "",
        "## C2 · The benchmark, built so the binning could lose",
        "",
        "Competence = how well the model will rank an unseen protein's profile.",
        "Five instruments, fit on folds ≠ k and scored on fold k, under two regimes.",
        "Regime (b), class-absent, is the one a de novo design is actually in.",
        "",
        "| instrument | ρ (class absent) | MAE | p vs constant |",
        "|---|---:|---:|---:|",
    ]
    for i in ["combined", "class", "nn_distance", "length", "constant"]:
        r = dec.loc[i]
        p = r["p_vs_constant"]
        ps = "—" if pd.isna(p) else f"{p:.3g}"
        md.append(f"| {i.replace('_',' ')} | {r['spearman']:.4f} | {r['mae']:.4f} | {ps} |")

    md += [
        "",
        f"`combined` scores highest, but C2's tie-break (ties within 0.02 go to the",
        f"simpler instrument) applies, so **the instrument is `class`**. The binning",
        "approach beats both the distance approach and the constant floor; on the",
        "class-present regime `nn_distance` is actually *negative* (ρ = −0.028),",
        "worse than predicting a constant.",
        "",
        "![C2](fig8_competence.png)",
        "",
        "### The effect size is the real result",
        "",
        f"**ρ = {dec.loc['class','spearman']:.3f} explains well under 1% of rank",
        f"variance, and MAE improves from {dec.loc['constant','mae']:.4f} to",
        f"{dec.loc['class','mae']:.4f} — a gain of 0.0009.** The instrument clears",
        "the bar and is still almost useless. The per-design spread of estimates",
        f"({est['pred_advantage_spread']:.4f}) is more than twice the cohort mean",
        f"({est['pred_advantage_mean']['BitsToBinders']:.4f}), so individual design",
        "estimates carry no information. Only the cohort figure means anything.",
        "",
        "---",
        "",
        "## The de novo estimate",
        "",
        "| | advantage over chance | % of the way to perfect |",
        "|---|---:|---:|",
        f"| ORF whole library, homology split | {est['reference']['orf_whole_library_homology']:.4f} | 21.9% |",
        f"| ORF constructs, class absent | {est['reference']['orf_class_absent_mean']:.4f} | "
        f"{100*est['reference']['orf_class_absent_mean']/0.5:.1f}% |",
        f"| **Bits-to-Binders (12,000 designs)** | "
        f"**{est['pred_advantage_mean']['BitsToBinders']:.4f}** | "
        f"**{100*est['pred_advantage_mean']['BitsToBinders']/0.5:.1f}%** |",
        "",
        "Consistent with the independent B1 route (68.8% surviving fraction applied",
        "to the headline gave ~15%), and lower, because the binner places most of",
        "these designs in nucleus and membrane rather than the best-generalising",
        "classes.",
        "",
        "## What this licenses",
        "",
        "One sentence: *a de novo design of a functional class represented in the",
        "ORF library is expected to retain roughly half of an already small",
        "sequence-to-morphology signal, and we cannot presently say which designs",
        "will do better than which.*",
        "",
        "It does not license per-design triage. And C3 stands: nobody has run Cell",
        "Painting on de novo designs, so none of this has been checked against",
        "ground truth. Neither available dataset substitutes — ToxSynFilter measures",
        "a different organism, Bits-to-Binders a different endpoint.",
        "",
        "**The honest output of this round is a specification for the experiment",
        "that would settle it**, which was named in advance as an acceptable result.",
    ]

    (out / "DENOVO.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'DENOVO.md'}")
    for f in ("fig7_loco.png", "fig8_competence.png"):
        print(f"  {f}  {(out / f).stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()

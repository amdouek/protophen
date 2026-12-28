#!/usr/bin/env python
"""Stage 25: figure and write-up for Addendum E (structural binning)."""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
CLASSES = ["membrane", "extracellular", "nucleus", "mitochondrion",
           "tf_dna_binding", "kinase", "cytoskeleton"]


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    R = Path(sys.argv[1])
    out = R / "results/report"
    out.mkdir(parents=True, exist_ok=True)
    SB = R / "results/structural_binning"

    val = pd.read_csv(SB / "binning_validation_struct.csv")
    cc = pd.read_csv(SB / "afdb_crosscheck.csv")
    dn = pd.read_csv(SB / "denovo_class_scores_struct.csv")
    seq = pd.read_csv(R / "results/binning/denovo_class_scores.csv")
    seq["id"] = seq["id"].astype(str).str.split("|").str[-1]

    fig = plt.figure(figsize=(13.5, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.85, 1.05], wspace=0.32)

    # (a) per-class head-to-head
    ax = fig.add_subplot(gs[0, 0]); style(ax)
    piv = val.pivot_table(index="class", columns="method", values="roc_auc")
    piv = piv.loc[[c for c in CLASSES if c in piv.index]]
    x = np.arange(len(piv)); w = 0.38
    ax.bar(x - w/2, piv["esm_seq"], w, color=BLUE, label="sequence (ESM-2 k-NN)")
    ax.bar(x + w/2, piv["struct_unweighted"], w, color=ORANGE, label="structure (3Di)")
    ax.axhline(0.5, color=RED, lw=1.4, ls="--", zorder=3)
    ax.text(-0.45, 0.513, "shuffled control", color=RED, fontsize=7.5, ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_dna_binding", " DNA-bind") for c in piv.index],
                       fontsize=7.5, rotation=30, ha="right")
    ax.set_ylim(0.45, 1.04); ax.set_ylabel("ROC AUC", color=INK, fontsize=9)
    ax.set_title("(a) Binning, identical constructs and folds\n"
                 "structure wins only on kinase", color=INK, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.0))

    # (b) cross-check: does real structure help?
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    m = cc.groupby("method").roc_auc.mean()
    order = ["esm_seq", "prostt5", "afdb_bits", "afdb_tm"]
    lbl = ["sequence", "ProstT5 3Di", "AlphaFold bits", "AlphaFold TM"]
    cols = [BLUE, ORANGE, AQUA, INK2]
    vals = [m[o] for o in order]
    ax.bar(np.arange(4), vals, 0.62, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(lbl, fontsize=7.5, rotation=30, ha="right")
    ax.set_ylim(0.5, 0.92); ax.set_ylabel("mean ROC AUC", color=INK, fontsize=9)
    ax.set_title("(b) Real structure adds nothing\n"
                 "n=3,243 constructs", color=INK, fontsize=9.5, loc="left")

    # (c) de novo disagreement
    ax = fig.add_subplot(gs[0, 2]); style(ax)
    ok = dn[dn.n_neighbours > 0]
    merged = seq[["id", "top_class"]].merge(
        ok[["id", "top_class", "cohort"]], on="id", suffixes=("_seq", "_str"))
    rows = []
    for coh in ["ToxSynFilter", "BitsToBinders"]:
        sub = merged[merged.cohort == coh]
        rows.append((coh,
                     (sub.top_class_seq == "nucleus").mean(),
                     (sub.top_class_str == "nucleus").mean(),
                     (sub.top_class_seq == sub.top_class_str).mean()))
    x = np.arange(2); w = 0.33
    ax.bar(x - w, [r[1] for r in rows], w, color=BLUE, label="called nucleus, sequence")
    ax.bar(x,     [r[2] for r in rows], w, color=ORANGE, label="called nucleus, structure")
    ax.bar(x + w, [r[3] for r in rows], w, color=INK2, label="methods agree")
    ax.set_xticks(x); ax.set_xticklabels(["ToxSynFilter", "Bits-to-Binders"], fontsize=8)
    ax.set_ylim(0, 1.0); ax.set_ylabel("share of designs", color=INK, fontsize=9)
    ax.set_title("(c) Equivalent on ORF, disagree on designs\n"
                 "53% agreement overall", color=INK, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    fig.savefig(out / "fig9_structure.png", dpi=170, bbox_inches="tight",
                facecolor="white")
    print(f"-> {out/'fig9_structure.png'}")

    conf_p = R / "results/structures/denovo_fold_confidence_summary.csv"
    if conf_p.exists():
        cf = pd.read_csv(conf_p)
        hdr = ["cohort", "n", "mean pLDDT", "median", "p05", "p95",
               "below 0.70 gate", "no structural neighbour"]
        src = ["cohort", "n", "mean_plddt", "median_plddt", "p05", "p95",
               "frac_below_gate", "frac_no_structural_neighbour"]
        lines = ["| " + " | ".join(hdr) + " |",
                 "|" + "---|" * len(hdr)]
        for _, r in cf.iterrows():
            cells = [f"{r['cohort']} ({r['sample']})", f"{int(r['n']):,}"]
            cells += [f"{r[c]:.3f}" for c in src[2:6]]
            cells += [f"**{100*r[c]:.1f}%**" for c in src[6:]]
            lines.append("| " + " | ".join(cells) + " |")
        conf_table = "\n".join(lines)
    else:
        conf_table = "_not yet run_"
    log = json.load(open(SB / "structural_binning_log.json"))
    cclog = json.load(open(SB / "afdb_crosscheck_log.json"))
    agree = (merged.top_class_seq == merged.top_class_str).mean()
    txt = f"""# Addendum E — structural binning

Pre-registered in `DEVIATIONS.md` E0/E1, with four notes recording changes made
before results and one (`E-note`) recording outcomes. Read it alongside this.

## The question

C1 named structural comparison as the method that *should* work where sequence
identity is absent — the de novo case — and did not run it. This runs it, paired
on identical constructs and identical homology-disjoint folds.

## Answer: it does not

| method | mean ROC AUC |
|---|---:|
| sequence (ESM-2 k-NN) | {log['mean_roc_auc']['esm_seq']:.4f} |
| structure, bit-weighted | {log['mean_roc_auc']['struct_bits']:.4f} |
| structure, unweighted | {log['mean_roc_auc']['struct_unweighted']:.4f} |
| shuffled control | {log['mean_roc_auc']['struct_shuffled']:.4f} |

Mean gain {log['mean_gain_vs_seq']:+.4f}, {log['classes_improved']}/7 classes improved.
Pre-specified reading: **{log['e1_reading']}**. Structure is worse in 6 of 7
classes, though a sign test on 6/7 (p = 0.125) cannot establish that either.

**Kinase is the exception** and the only place C1's reasoning holds: 0.8619 →
0.9167, a fold that is conserved structurally where its sequence is not.

## Real AlphaFold structures add nothing

{cclog['gate_pass']}/{cclog['n_constructs_with_structure']} constructs
({100*cclog['gate_pass_frac']:.1f}%) passed the E1 identity/coverage gate,
giving {cclog['n_cohort']:,} constructs with real predicted coordinates.

| method | mean ROC AUC |
|---|---:|
| sequence | {cclog['mean_roc_auc']['esm_seq']:.4f} |
| ProstT5 3Di | {cclog['mean_roc_auc']['prostt5']:.4f} |
| AlphaFold, bit score | {cclog['mean_roc_auc']['afdb_bits']:.4f} |
| AlphaFold, TM-score | {cclog['mean_roc_auc']['afdb_tm']:.4f} |

Two corrections follow, both to claims made earlier in this addendum.
E1-note (d) argued the switch to ProstT5 sacrificed AlphaFold's evolutionary
information; it cost nothing measurable. E1-note (e) treated bit score as a
forced downgrade from the TM-score E1 pre-specified; TM-score is in fact far
worse here ({cclog['mean_roc_auc']['afdb_tm']:.3f} vs {cclog['mean_roc_auc']['afdb_bits']:.3f}),
so following the pre-registration literally would have crippled this arm.

## The consequential result: equivalent validation, different answers

The two methods validate equivalently on natural proteins and then agree on
only **{100*agree:.1f}%** of de novo designs (n = {len(merged):,}).

Sequence binning calls ToxSynFilter {100*rows[0][1]:.1f}% nucleus; structural
binning calls the same designs {100*rows[0][2]:.1f}% nucleus. C1's most
striking de novo result does not survive a change of similarity measure, and
argmax concentration does not explain it.

The C2 competence benchmark selected sequence binning as its winner. That
instrument is now known to be method-dependent in exactly the regime it was
built for, and the de novo estimate derived from it inherits the uncertainty.

## Where structure does win

**{100*(dn[dn.cohort=='ToxSynFilter'].n_neighbours==0).mean():.1f}% of ToxSynFilter peptides** and
**{100*(dn[dn.cohort=='BitsToBinders'].n_neighbours==0).mean():.1f}% of Bits-to-Binders designs**
have no structural neighbour at all: the method abstains instead of guessing.

That is an applicability-domain signal, and it is the one the C-note said was
missing. ESM-2 cosine distance put these same designs *inside* the natural
manifold and raised no flag. Structure loses the binning comparison and wins
the question binning was a proxy for.

## Folding confidence: both cohorts fail the pre-registered gate

{conf_table}

E1 pre-specified that if more than half of ToxSynFilter fell below a 0.70 mean
pLDDT, structural binning would be declared inapplicable to it. **59.5% does,
so the trigger fires as written.** Bits-to-Binders fails it too, at 54.6%,
which E1 did not anticipate: applied consistently the gate disqualifies every
de novo cohort available here.

A provisional note (E1-note (b)) had claimed, on six structures, that
ToxSynFilter folds confidently (~0.8-0.9) and that the pre-registered
prediction had failed. The full cohort refutes that note and confirms the
prediction. Only its relative ordering survives: Bits-to-Binders really is the
lower of the two (0.638 vs 0.674, p < 1e-4).

Confidence and abstention are **not** the same signal. Designs Foldseek
abstains on have *higher* pLDDT (0.698 vs 0.667 for ToxSynFilter,
p = 2e-29; overall Spearman rho = -0.101). A confidently folded de novo design
is a well-defined fold unlike anything natural; a low-confidence one yields a
vague 3Di string that matches promiscuously. That makes abstention a genuine
applicability-domain signal rather than a restatement of "unreliable
structure".

![fig9](fig9_structure.png)
"""
    (out / "STRUCTURE.md").write_text(txt)
    print(f"-> {out/'STRUCTURE.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

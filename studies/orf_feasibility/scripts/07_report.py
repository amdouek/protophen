#!/usr/bin/env python
"""
Stage 7: figures and the results table.

Produces the three things the study exists to communicate:

  fig1_signal.png    retrieval performance vs chance, every representation,
                     with the global-mean floor and shuffled-label null shown
                     on the same axes
  fig2_leakage.png   the random vs homology-disjoint gap -- the co-primary result
  fig3_r2_vs_rank.png  why retrieval was chosen over R^2: per-feature R^2
                     against retrieval enrichment for the same models
  RESULTS.md         the numbers, written out plainly

Run:
    python scripts/07_report.py \
        --benchmark studies/orf_feasibility/results/benchmark \
        --splits studies/orf_feasibility/results/splits/splits_log.json \
        --dataset studies/orf_feasibility/results/dataset/filter_log.json \
        --outdir studies/orf_feasibility/results/report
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

ORDER = ["global_mean", "length", "aa_comp", "physchem", "esm2_mean", "esm2_meanvar"]
PRETTY = {
    "global_mean": "global mean\n(floor)",
    "length": "length\n(1-d)",
    "aa_comp": "AA composition\n(20-d)",
    "physchem": "physicochemical\n(21-d)",
    "esm2_mean": "ESM-2 mean\n(1280-d)",
    "esm2_meanvar": "ESM-2 mean+var\n(2560-d)",
}
C_RANDOM, C_HOM, C_NULL = "#4C72B0", "#C44E52", "#BBBBBB"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, type=Path)
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--dataset", type=Path, default=None)
    p.add_argument("--activity", type=Path, default=None)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--gate", default="all")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    res = pd.read_csv(args.benchmark / "results.csv")
    res = res[res["gate"] == args.gate]
    res["top1_x"] = res["top1"] / res["top1_chance"]
    res["top10_x"] = res["top10"] / res["top10_chance"]

    real = res[~res["representation"].str.contains("__shuffled")]
    shuf = res[res["representation"].str.contains("__shuffled")]

    present = [r for r in ORDER if r in set(real["representation"])]

    def stat(rep: str, regime: str, col: str) -> tuple[float, float]:
        s = real[(real["representation"] == rep) & (real["regime"] == regime)][col]
        return (float(s.mean()), float(s.std())) if len(s) else (np.nan, np.nan)

    # ---------------- Figure 1: signal vs chance ----------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(present))
    w = 0.38
    for i, (regime, colour, lab) in enumerate(
        [("random", C_RANDOM, "random split"), ("homology", C_HOM, "homology-disjoint split")]
    ):
        means = [stat(r, regime, "top1_x")[0] for r in present]
        sds = [stat(r, regime, "top1_x")[1] for r in present]
        ax.bar(x + (i - 0.5) * w, means, w, yerr=sds, capsize=3,
               color=colour, label=lab, edgecolor="white", linewidth=0.8)

    shuf_mean = float(shuf["top1_x"].mean()) if len(shuf) else 1.0
    ax.axhline(1.0, color="black", lw=1.2, ls="--", zorder=0)
    ax.text(len(present) - 0.45, 1.06, "chance", fontsize=9, ha="right", color="black")
    ax.axhline(shuf_mean, color=C_NULL, lw=4, alpha=0.6, zorder=0)
    ax.text(-0.45, shuf_mean * 1.08, "shuffled-label null", fontsize=9, color="#888888")

    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY.get(r, r) for r in present], fontsize=9)
    ax.set_ylabel("top-1 retrieval, × chance")
    ax.set_title("Does protein sequence predict Cell Painting phenotype?\n"
                 "JUMP-CP ORF arm, 722-d Harmony-corrected profiles", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.outdir / "fig1_signal.png", dpi=180)
    plt.close(fig)

    # ---------------- Figure 2: the leakage gap ----------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for r in present:
        if r == "global_mean":
            continue
        a = stat(r, "random", "top1_x")[0]
        b = stat(r, "homology", "top1_x")[0]
        ax.plot([0, 1], [a, b], "o-", lw=2, ms=8, label=PRETTY.get(r, r).replace("\n", " "))
        ax.annotate(f"{(a - b) / max(a, 1e-9) * 100:+.0f}%", xy=(1.03, b),
                    fontsize=8, va="center")
    ax.axhline(1.0, color="black", lw=1, ls="--", zorder=0)
    ax.set_xlim(-0.15, 1.35)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["random split\n(45% of test has a\nhomolog in train)",
                        "homology-disjoint\n(0% by construction)"], fontsize=9)
    ax.set_ylabel("top-1 retrieval, × chance")
    ax.set_title("How much apparent performance is homology leakage?", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.outdir / "fig2_leakage.png", dpi=180)
    plt.close(fig)

    # ---------------- Figure 3: R^2 is the wrong endpoint ----------------
    fig, ax = plt.subplots(figsize=(7, 5))
    for regime, colour in (("random", C_RANDOM), ("homology", C_HOM)):
        sub = real[real["regime"] == regime]
        ax.scatter(sub["r2_median"], sub["top1_x"], s=28, alpha=0.75,
                   color=colour, label=regime, edgecolor="white", linewidth=0.5)
    ax.axhline(1.0, color="black", lw=1, ls="--", zorder=0)
    ax.axvline(0.0, color="black", lw=1, ls="--", zorder=0)
    ax.set_xlabel("median per-feature $R^2$")
    ax.set_ylabel("top-1 retrieval, × chance")
    ax.set_title("$R^2$ near zero while retrieval is clearly above chance\n"
                 "(why retrieval is the primary endpoint)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.outdir / "fig3_r2_vs_rank.png", dpi=180)
    plt.close(fig)

    # ---------------- RESULTS.md ----------------
    lines = ["# ORF feasibility study — results", ""]
    if args.dataset and args.dataset.exists():
        d = json.loads(args.dataset.read_text())
        lines += [
            "## Dataset", "",
            f"- **{d.get('n_constructs_final', '?'):,} constructs** "
            f"({d.get('n_genes_final', '?'):,} genes, "
            f"{d.get('n_transcripts_final', '?'):,} transcripts)",
            f"- **{d.get('n_features', '?')} features** "
            "(JUMP ORF v1.0a, wellpos→cc→var→mad→outlier→featselect→sphering→harmony)",
            f"- median {d.get('replicate_wells_median', '?'):.0f} replicate wells per construct",
            "",
        ]
    if args.splits and args.splits.exists():
        s = json.loads(args.splits.read_text())
        leak = s.get("mean_test_frac_with_train_homolog", {})
        lines += [
            "## Splits", "",
            f"- {s.get('n_clusters', '?'):,} MMseqs2 clusters at "
            f"{s.get('min_seq_id', '?'):.0%} identity / {s.get('coverage', '?'):.0%} coverage",
            f"- {s.get('pct_in_singletons', 0):.1f}% of sequences are singletons",
            f"- test constructs with a homolog in train: "
            f"**{leak.get('random', 0) * 100:.1f}%** (random) vs "
            f"**{leak.get('homology', 0) * 100:.1f}%** (homology-disjoint)",
            "",
        ]

    lines += ["## Retrieval (primary endpoint)", "",
              "| representation | regime | top-1 | × chance | top-10 × chance | MRR | rank %ile | median R² |",
              "|---|---|---|---|---|---|---|---|"]
    for r in present + sorted(set(shuf["representation"])):
        for regime in ("random", "homology"):
            src = real if "__shuffled" not in r else shuf
            s = src[(src["representation"] == r) & (src["regime"] == regime)]
            if not len(s):
                continue
            lines.append(
                f"| `{r}` | {regime} | {s['top1'].mean():.4f} | "
                f"{s['top1_x'].mean():.2f}× | {s['top10_x'].mean():.2f}× | "
                f"{s['mrr'].mean():.4f} | {s['rank_pct'].mean():.3f} | "
                f"{s['r2_median'].mean():.4f} |"
            )
    lines += ["", "`rank %ile` is the mean percentile rank of the true profile; "
                  "0.500 is chance, lower is better.", ""]

    (args.outdir / "RESULTS.md").write_text("\n".join(lines))
    print(f"Wrote figures and RESULTS.md -> {args.outdir}")


if __name__ == "__main__":
    main()

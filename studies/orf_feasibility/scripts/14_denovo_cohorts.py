#!/usr/bin/env python
"""
Stage 14: assemble the published de novo design cohorts (DEVIATIONS Addendum C).

Two cohorts, neither of which has Cell Painting data -- nobody has run Cell
Painting on de novo designs, which is the gap this whole study is circling:

  ToxSynFilter  "Designing de-novo proteins with low host-cell toxicity
                through protein language model screening", bioRxiv 2026,
                doi:10.64898/2026.12.04.771467 (wilkelab/ToxSynFilter).
                ~7,300 BindCraft-designed peptides, pooled depletion assay in
                *E. coli*. Toxicity from DESeq2 log2 fold change.
                Author list unconfirmed as of 2026-12-28; an earlier version
                of this docstring attributed it to "Chang & Zhang", which
                could not be verified against the preprint.

  BitsToBinders Kosonocky et al., "Validation and analysis of 12,000 AI-driven
                CAR-T designs in the Bits to Binders competition",
                Mol Syst Biol 22, 1688-1712 (2026),
                doi:10.1038/s44320-026-00246-1 (kosonocky/bits-to-binders).
                12,000 CD20-targeting binders, 80 aa each, CAR-T functional
                readouts in human T cells.

C0 demoted ToxSynFilter to a *negative control* before any of this was run: its
designs are shorter than every construct in the ORF cohort, so the model has no
support there at all and any confident estimate for it indicts the instrument
rather than the designs.

Toxicity label
--------------
The upstream README says to use its `label` column rather than `log2FoldChange`,
but that column ships inside a 2.96 GB bundle we do not pull. The label is
therefore *derived* here as (padj < 0.05) AND (log2FoldChange < -1), i.e.
significantly depleted. Two checks support the direction: the resulting toxic
fraction reproduces the published ~30%, and the fold-change distribution has a
long depleted tail (21.3% below -2) against a negligible enriched one (1.6%
above +2), which is what a growth-depletion screen looks like and not what the
opposite convention would produce. The derivation is reported with the output so
it can be overridden by anyone who pulls the bundle.

Outputs (to --outdir):
    denovo_cohorts.csv   id, cohort, sequence, length, phenotype fields
    denovo.fasta         all sequences passing QC
    cohort_log.json      counts, translation frames, QC losses

Run:
    python scripts/14_denovo_cohorts.py \
        --raw /path/to/downloaded/csvs \
        --outdir studies/orf_feasibility/results/denovo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AAS = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 20

CODONS = {}
_B = "TCAG"
_AA = ("FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")
for _i, _a in enumerate(_AA):
    CODONS[_B[_i // 16] + _B[(_i // 4) % 4] + _B[_i % 4]] = _a


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--tox-lfc", type=float, default=-1.0)
    p.add_argument("--tox-padj", type=float, default=0.05)
    return p.parse_args()


def translate(dna: str, frame: int) -> str:
    s = dna.upper()[frame:]
    s = s[: len(s) - len(s) % 3]
    return "".join(CODONS.get(s[i:i + 3], "X") for i in range(0, len(s), 3))


def clean_cds(dna: str) -> str | None:
    """Translate only reads that are unambiguously a clean coding sequence.

    `merged_7k_BindCraft_counts.csv` holds *observed sequencing reads*, not the
    designed constructs, so a substantial fraction carry indels. The giveaway is
    that only 48% begin with ATG and only 55% are stop-free in frame 0, while
    the library's common 5' prefixes all start ATG -- if the reads were clean,
    frame 0 would be right for essentially all of them.

    Choosing, per read, whichever frame happens to look longest "rescues" those
    reads by inventing a peptide the experiment never expressed. That is worse
    than dropping them, because it feeds confident nonsense to ESM-2. So a read
    is kept only if it starts with ATG *and* is stop-free in frame 0.

    This keeps 3,187 of 7,286 (43.7%). The discarded reads are not biased with
    respect to the phenotype -- toxic rate 27.5% among kept vs 28.2% among
    discarded -- so the filter costs power, not validity.
    """
    s = dna.upper()
    if not s.startswith("ATG"):
        return None
    pep = translate(s, 0)
    return None if "*" in pep else pep


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    log: dict = {}

    # ------------------------------------------------------- ToxSynFilter
    cnt = pd.read_csv(args.raw / "toxsyn_7k_counts.csv")
    de = pd.read_csv(args.raw / "toxsyn_7k_deseq.csv")
    t = cnt.merge(de, on="ID", how="inner", validate="one_to_one")

    t["sequence"] = [clean_cds(str(d)) for d in t["Sequence"]]
    t["toxic"] = ((t["padj"] < args.tox_padj)
                  & (t["log2FoldChange"] < args.tox_lfc)).astype(int)

    kept = t["sequence"].notna()
    log["toxsyn_read_qc"] = {
        "reads": int(len(t)),
        "clean_cds_kept": int(kept.sum()),
        "pct_kept": round(100 * float(kept.mean()), 1),
        "toxic_pct_kept": round(100 * float(t.loc[kept, "toxic"].mean()), 1),
        "toxic_pct_discarded": round(100 * float(t.loc[~kept, "toxic"].mean()), 1),
        "note": ("reads are NGS observations with indels; kept only those "
                 "starting ATG and stop-free in frame 0. Discard is unbiased "
                 "with respect to toxicity (see the two rates above)."),
    }
    t = t[kept].copy()
    t = t.rename(columns={"ID": "id", "log2FoldChange": "effect"})
    t["cohort"] = "ToxSynFilter"
    t["assay"] = "E. coli pooled depletion"
    t["in_length_support"] = False      # established in C0, before any analysis

    # ------------------------------------------------------ BitsToBinders
    b = pd.read_csv(args.raw / "b2b_12k_results.csv", low_memory=False)
    b = b.rename(columns={"global_id": "id", "leah_12k_logFC": "effect"})
    keep = ["id", "sequence", "effect"]
    for c in ("leah_12k_FDR", "leah_12k_Significant", "leah_12k_final_score",
              "leah_top10_cytotox_AUC_R_minus_K"):
        if c in b.columns:
            keep.append(c)
    b = b[keep].copy()
    b["cohort"] = "BitsToBinders"
    b["assay"] = "human CAR-T function"
    b["toxic"] = np.nan                 # not a toxicity readout; kept explicit
    b["in_length_support"] = True       # extreme tail, but inside the range

    # ------------------------------------------------------------- merge
    cols = ["id", "cohort", "sequence", "effect", "toxic", "assay",
            "in_length_support"]
    df = pd.concat([t[cols], b[cols]], ignore_index=True)

    n0 = len(df)
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    ok_alpha = df["sequence"].map(lambda s: bool(s) and set(s) <= AAS)
    ok_len = df["sequence"].str.len() >= MIN_LEN
    log["qc"] = {
        "input": int(n0),
        "dropped_nonstandard_residues": int((~ok_alpha).sum()),
        "dropped_too_short": int((ok_alpha & ~ok_len).sum()),
    }
    df = df[ok_alpha & ok_len].reset_index(drop=True)
    df["length"] = df["sequence"].str.len()
    df = df.drop_duplicates(subset=["cohort", "sequence"]).reset_index(drop=True)
    log["qc"]["after_dedup"] = int(len(df))

    df.to_csv(args.outdir / "denovo_cohorts.csv", index=False)
    with (args.outdir / "denovo.fasta").open("w") as fh:
        for _, r in df.iterrows():
            fh.write(f">{r['cohort']}|{r['id']}\n{r['sequence']}\n")

    for c, g in df.groupby("cohort"):
        log[c] = {
            "n": int(len(g)),
            "length_min": int(g["length"].min()),
            "length_median": int(g["length"].median()),
            "length_max": int(g["length"].max()),
            "n_toxic": (int(g["toxic"].sum()) if g["toxic"].notna().any() else None),
            "pct_toxic": (round(100 * float(g["toxic"].mean()), 1)
                          if g["toxic"].notna().any() else None),
        }
        print(f"{c:15} n={len(g):6,}  len {g['length'].min()}-{g['length'].max()} "
              f"(median {int(g['length'].median())})", end="")
        if g["toxic"].notna().any():
            print(f"  toxic {int(g['toxic'].sum()):,} ({100*g['toxic'].mean():.1f}%)")
        else:
            print("  [no toxicity readout]")

    log["toxicity_label"] = {
        "derived": True,
        "rule": f"padj < {args.tox_padj} and log2FoldChange < {args.tox_lfc}",
        "note": "upstream `label` column lives in a 2.96 GB bundle not pulled here",
    }
    (args.outdir / "cohort_log.json").write_text(json.dumps(log, indent=2))
    print(f"\nToxSyn read QC: {log['toxsyn_read_qc']}")
    print(f"QC: {log['qc']}")
    print(f"-> {args.outdir}")


if __name__ == "__main__":
    main()

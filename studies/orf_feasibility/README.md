# ORF feasibility study — pre-registered design

**Status:** design frozen before data inspection. Written 2026-12-25.

**One-line question:** Does a protein's sequence predict the morphological
phenotype caused by overexpressing it, in genes held out at the homology level?

---

## 1. Why this study exists

ProToPhen's premise is that a protein's design parameters predict the cellular
phenotype it evokes. That premise has never been tested, by us or by anyone
else. As of December 2026 no published work maps protein *sequence* to Cell
Painting phenotype.

Before proposing wet-lab work on de novo designed proteins, we test the
assumption on the most favourable data that exists: the JUMP-CP ORF arm, in
which ~12,600 **natural human proteins** are individually overexpressed in U2OS
cells and profiled by Cell Painting.

This is deliberately a **ceiling experiment**. Natural proteins are in-distribution
for protein language models, the sample size is ~10x what any de novo campaign
could produce, and the perturbation is clean intracellular expression rather
than exogenous delivery. If the mapping is not learnable here, it will not be
learnable for de novo proteins, and the original project design needs to change.

A negative result is therefore a publishable result, **provided the analysis was
specified in advance**. That is what this document is for.

---

## 2. Data

**Phenotype.** JUMP-CP ORF arm, `cpg0016-jump`, profile
`ORF/v1.0a/profiles_wellpos_cc_var_mad_outlier_featselect_sphering_harmony.parquet`.

This is the consortium's canonical ORF recipe:
`wellpos -> cell-count regression -> variance -> MAD -> outlier removal ->
feature selection -> sphering -> Harmony`.

We use it as-is rather than re-deriving corrections. Two reasons: the well-position
step is load-bearing (~99.4% of ORF IDs occur at a single well position across all
plates they appear on, so an uncorrected latent partly encodes plate geometry), and
Harmony is the batch correction of record (Arevalo et al., *Nat Commun* 2024, which
found sphering alone no better than baseline).

Note that post-Harmony feature columns are anonymised. Where named CellProfiler
features are needed for interpretation, the `..._featselect` profile is the
pre-correction sibling to use instead.

**Protein sequence.** Derived from `Metadata_Transcript` (RefSeq accession) in the
JUMP ORF metadata table, **not** from a gene-symbol lookup against UniProt.

This matters more than it looks. The ORF library contains 13,549 distinct
transcripts collapsing onto 12,597 gene symbols, and `Metadata_Prot_Match` shows
only 54.6% of constructs are a 100% protein match to reference, with 7.3% below
50%. Keying sequences on gene symbol therefore mislabels the protein actually
expressed in a large fraction of wells. We key on the transcript that was cloned.

---

## 3. Inclusion criteria (pre-specified)

Applied in this order:

1. `Metadata_pert_type == "trt"`
2. `Metadata_Taxon_ID == "9606"`
3. Transcript accession prefix in `{NM_, XM_}` — protein-coding only.
   This drops 307 `NR_` and 53 `XR_` non-coding RNA entries, which have no
   protein product.
4. `Metadata_Prot_Match >= 95`
   Primary analysis. Sensitivity analyses at `== 100`, `>= 90`, and no filter.
   Constructs with blank `Prot_Match` (n=822) are excluded from the primary
   analysis and included in the no-filter sensitivity arm.
5. Protein length 50–2000 aa.
6. Gene has >= 2 replicate wells.

**Phenotypic activity gate.** Primary analysis is restricted to genes that are
phenotypically active, by copairs mean average precision against the plate's
negative controls at FDR < 0.05. Rationale: a gene with no detectable phenotype
has no signal to predict, so including it measures our ability to predict noise
and will dilute any real effect. Published expectation is that ~56% of ORF genes
are active. **Both gated and ungated results are reported** — the gated number is
primary, the ungated number is the honest whole-library number.

---

## 4. Target

Per-gene consensus profile = **median across replicate wells** of the
Harmony-corrected profile, aggregated on `Metadata_NCBI_Gene_ID`.

Median rather than mean, per JUMP convention and for outlier robustness.

Dimensionality is whatever the parquet actually contains (expected ~720–760,
**not** the 1500 assumed by earlier ProToPhen configs). It will be measured and
recorded, not assumed.

---

## 5. Splits — the co-primary result

Two splitting regimes over the same data and models:

- **Random split.** Genes assigned to train/test at random.
- **Homology-disjoint split.** Protein sequences clustered with MMseqs2 at 30%
  identity / 80% coverage; whole clusters assigned to a single fold, so no test
  protein has a detectable homolog in training.

5-fold cross-validation in both regimes, identical model and hyperparameter
protocol.

**The gap between these two is itself a headline result.** Protify (bioRxiv, Nov
2026) found that mean-pooled protein language model probes collapse from useful
to near-zero R² once homology is controlled, and argued much published pLM
performance reflects leakage. De novo designed proteins are by definition the
low-homology regime, so the homology-disjoint number is the only one that
transfers to ProToPhen's actual use case. We report both and quantify the
inflation.

---

## 6. Endpoints

**Primary: retrieval.** Given a held-out gene's predicted profile, rank all
held-out genes' true consensus profiles by cosine similarity. Report top-1
accuracy, top-10 accuracy, and mean reciprocal rank, against a label-permutation
null with 1000 permutations.

Retrieval rather than R² because R² against a 723-dimensional correlated target
is dominated by the global mean profile — a model that predicts the training
mean for every gene scores respectably and has learned nothing gene-specific.
Retrieval asks the question we actually care about: does the prediction carry
information about *which* protein this was?

**Secondary.**
- Per-gene cosine similarity between predicted and true profile, vs. permutation null.
- Per-feature R², reported as a distribution, never as a single pooled number.
- Fraction of genes whose predicted profile is phenotypically active by mAP.

---

## 7. Models and representations

Ridge regression throughout the primary analysis. Closed-form, one
hyperparameter, selected by inner cross-validation on training folds only. A
small MLP is run as a secondary arm. Deep architectures are deliberately excluded
from the primary analysis: with a possible null result on the line, the model
must not be a source of researcher degrees of freedom.

Representations, in increasing order of information:

| # | Representation | Purpose |
|---|---|---|
| 0 | Global mean profile | Floor. Any model that cannot beat this has learned nothing. |
| 1 | Shuffled labels | Null. Calibrates the metric under no signal. |
| 2 | Protein length (1-d) | Detects trivial length confounding. |
| 3 | Amino-acid composition (20-d) | Cheapest real sequence signal. |
| 4 | Physicochemical scalars (~19-d) | MW, pI, GRAVY, aromaticity, instability, etc. Dipeptide composition excluded — 400 bins over ~99 observed dipeptides is near-pure noise. |
| 5 | ESM-2 650M, mean-pooled | The naive standard, and the configuration Protify showed collapses. |
| 6 | ESM-2 650M, mean+var pooled | Protify's recommended compute-light default. |
| 7 | ESM-2 650M, residue-level + attention head | Only if 5/6 show signal. Protify recovered R²=0.248 this way where pooling gave 0.039. |

Baselines 0–4 are not padding. If amino-acid composition matches ESM-2, that is
the result, and it is a useful one.

---

## 8. Pre-specified interpretation

- **If homology-disjoint retrieval does not beat the permutation null:** report as
  a negative result. Claim: "protein sequence does not predict overexpression
  morphology at this scale and with these representations", with scope limits
  stated explicitly. This redirects ProToPhen away from sequence-to-phenotype
  regression and toward measurement and characterisation.
- **If it does beat the null:** quantify the effect, then determine which gene
  classes carry it. The mechanistic story lives in that breakdown, not in the
  headline number.
- **In either case** the random-vs-homology gap is reported, because it is
  directly useful to anyone else attempting this.

No outcome-dependent changes to inclusion criteria, endpoints, or models. Any
deviation from this document is logged in `DEVIATIONS.md` with its reason.

---

## 9. What this study does not test

Stated plainly so it is not over-read:

- **Exogenously applied protein.** JUMP ORFs are expressed intracellularly from
  a plasmid. ProToPhen's proposed assay adds recombinant protein to cells. These
  are different perturbation modalities, and the JUMP consortium's own finding is
  that ORF-to-compound matching largely fails even within the same bucket, cell
  line and plates.
- **De novo sequences.** All proteins here are natural and in-distribution for
  ESM-2. De novo designs are not.
- **Dose.** One expression level per construct, and it is not measured.
- **Cell context.** U2OS only, 48 h.
- **Tag effects.** All constructs are pLX_304, so every protein carries a
  C-terminal V5 tag. Constant across the library, so it should not confound
  relative comparisons, but it is not nothing.

The result bounds what is achievable under *favourable* conditions. It does not
establish what happens under ProToPhen's intended ones.

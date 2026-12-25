# Deviations from the pre-registered design

Every departure from `README.md` is logged here with its reason and the date it
was made. Deviations made *before* any outcome was computed are marked as such,
because that is the distinction that matters for interpreting a null result.

---

## D1 — Unit of analysis: construct, not gene

**Date:** 2026-12-25
**Stage:** before any model was fit or endpoint computed.
**Prereg said:** "Per-gene consensus profile ... aggregated on
`Metadata_NCBI_Gene_ID`" (§4).
**Changed to:** aggregate on `Metadata_JCP2022` (construct).

**Reason.** Discovered on inspecting the metadata join. The ORF library contains
13,549 distinct transcripts collapsing onto 12,597 gene symbols, so gene-level
aggregation merges constructs that express *different protein isoforms* into a
single target. Since the study asks whether a given protein sequence predicts a
given phenotype, the unit must be the thing with one sequence: the construct.

Each construct has a median of 5 replicate wells (min 4), which is ample for a
stable consensus, so nothing is lost in replicate depth.

**Side benefit, not the motivation.** Because homology clustering is performed on
the protein sequences themselves, multiple constructs of the same gene cluster at
~100% identity and are automatically assigned to the same fold. This closes the
isoform-leakage route as well as the paralog route, with no extra machinery.

**Effect on interpretation:** none adverse. Counts will be reported per construct
and per gene so results remain comparable to published ORF-arm numbers.

---

## D2 — Profile dimensionality recorded as measured

**Date:** 2026-12-25
**Stage:** before modelling.
**Prereg said:** "expected ~720–760" (§4).
**Measured:** **722** feature columns (`X_1` … `X_722`) across 81,660 wells,
225 plates, in
`ORF/v1.0a/profiles_wellpos_cc_var_mad_outlier_featselect_sphering_harmony.parquet`.

Not a deviation so much as the resolution of a stated unknown. Recorded because
earlier ProToPhen configs hard-coded `cell_painting_dim: 1500`, which is the raw
pre-feature-selection CellProfiler count and not the dimensionality of any
profile the consortium actually distributes.

---

## D3 — Well-position confounding recorded before the activity gate is interpreted

**Date:** 2026-12-25
**Stage:** before the activity gate was computed or any gated result seen.

**Observation.** Measured directly from the filtered well table: every construct
has its replicates spread across 4–5 *different plates* but at a **single well
position** — 11,656 of 11,704 constructs (99.6%) occupy exactly one position
across every plate they appear on.

**Why it is recorded here.** The pre-registered activity gate (§3) is
replicate-retrieval mAP: a construct is "active" if its replicate wells retrieve
each other better than chance. Because replicates share a well position, any
residual position effect that survived correction is *perfectly confounded with
construct identity* and will inflate replicate retrieval — i.e. it will look like
phenotypic activity.

We use the `wellpos`-corrected profile precisely because of this, so the effect
should be largely removed. But "largely" is not "demonstrably", and the gate
cannot distinguish residual position signal from biology.

**Consequence for interpretation.** The activity gate is treated as a
*sensitivity arm*, not as ground truth. The ungated whole-library number remains
the honest headline, exactly as §3 already specified. No change to the primary
endpoint.

**Note this cuts only one way.** Position confounding could inflate the *activity
gate*; it cannot manufacture a sequence→phenotype association, because protein
sequence is not a function of well position. A positive retrieval result is
therefore not explained by this.

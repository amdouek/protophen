# Addendum F — what morphology is predictable, and does transformation help?

Pre-registered in `DEVIATIONS.md` (Addendum F) before any of it was run.
Figure: `fig10_stratify.png`.

## The short version

1. **No aspect of morphology is preferentially predictable.** All 24 named
   feature families score *below* a random draw of the same number of features.
2. **Whitening is worth +70%; Harmony is worth nothing.** The single largest
   effect in this entire study is a preprocessing step that was already made
   for us.
3. **The headline survives its hardest confound test.** Removing library-batch
   structure costs the frozen result 2.7%.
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
one falls below it, by 7% to 33%.

| partition | family | n_features | advantage | null_mean | null_q975 | rel |
|---|---|---|---|---|---|---|
| compartment | Nuclei | 238 | 0.0778 | 0.0840 | 0.0859 | -7.3% |
| measurement | other | 12 | 0.0478 | 0.0523 | 0.0589 | -8.7% |
| compartment | Cytoplasm | 258 | 0.0764 | 0.0850 | 0.0870 | -10.1% |
| channel | none | 182 | 0.0751 | 0.0836 | 0.0859 | -10.2% |
| measurement | Intensity | 51 | 0.0665 | 0.0742 | 0.0796 | -10.4% |
| channel | ER+RNA | 13 | 0.0483 | 0.0539 | 0.0617 | -10.5% |
| compartment | Cells | 226 | 0.0755 | 0.0848 | 0.0871 | -11.0% |
| channel_supp | cross_channel_all | 99 | 0.0679 | 0.0799 | 0.0832 | -15.0% |
| measurement | Correlation | 99 | 0.0679 | 0.0799 | 0.0832 | -15.0% |
| measurement | AreaShape | 97 | 0.0666 | 0.0803 | 0.0828 | -17.1% |
| measurement | RadialDistribution | 179 | 0.0676 | 0.0829 | 0.0853 | -18.4% |
| channel | DNA+ER | 12 | 0.0426 | 0.0523 | 0.0589 | -18.6% |
| channel | ER | 92 | 0.0620 | 0.0791 | 0.0826 | -21.6% |
| channel | other | 26 | 0.0473 | 0.0616 | 0.0660 | -23.2% |
| measurement | Texture | 161 | 0.0637 | 0.0833 | 0.0859 | -23.4% |
| channel | Mito | 67 | 0.0538 | 0.0711 | 0.0759 | -24.3% |
| measurement | Granularity | 123 | 0.0616 | 0.0820 | 0.0846 | -24.9% |
| channel | RNA | 77 | 0.0579 | 0.0782 | 0.0811 | -25.9% |
| channel | DNA | 116 | 0.0602 | 0.0817 | 0.0847 | -26.3% |
| channel | AGP+DNA | 14 | 0.0402 | 0.0550 | 0.0632 | -26.9% |
| channel | DNA+RNA | 14 | 0.0397 | 0.0550 | 0.0632 | -27.8% |
| channel | DNA+Mito | 10 | 0.0333 | 0.0485 | 0.0541 | -31.4% |
| channel | AGP | 89 | 0.0528 | 0.0774 | 0.0804 | -31.8% |
| channel | AGP+RNA | 10 | 0.0327 | 0.0485 | 0.0541 | -32.5% |

A coherent biological family is internally redundant: its features measure
overlapping things, so its effective dimensionality is far below its feature
count. A random draw of the same size samples across compartments, channels and
measurement types, and so carries more independent information. Effective
dimensionality relative to a size-matched random draw correlates with
performance relative to the null at Spearman +0.47 (p = 0.019, n = 24) —
it explains part of the pattern, not all of it.

The whole uncorrected 722-feature profile has a participation ratio of
**21.2**: 722 named measurements carry about 21 independent
dimensions of variation.

### What this licenses

No stain can be dropped. The signal is not concentrated in DNA, or in Mito, or
in texture; it is spread thinly across all of them, and the combination carries
more than any part. For an experiment designed to detect sequence-to-morphology
association, that is a direct instruction: keep the full Cell Painting panel,
and expect no single channel to carry the result.

## F2 — does batch correction create or destroy the signal?

Identical constructs, folds and representation; only the correction varies.

| stage | advantage | sd_over_folds |
|---|---|---|
| featselect | 0.0841 | 0.0087 |
| sphering | 0.1431 | 0.0115 |
| harmony | 0.1432 | 0.0101 |

- uncorrected -> whitened: **+0.0591 (+70.2%)**, 5/5 folds, paired p = 3.7e-05
- whitened -> + Harmony: +0.0000 (+0.0%), 1/5 folds, paired p = 0.98

**Pre-specified reading 1.** The signal rises along the ladder, so the frozen
headline is conservative rather than inflated. Whitening clears the E0(b)
materiality bar — +70% against a 20% threshold, consistent in 5/5 folds — and
is the **only intervention anywhere in this study to do so**. It is not one of
ours. It was already in the published pipeline we adopted.

Harmony, the step that gives the profile its name and anonymises its features,
contributes nothing measurable to this endpoint.

The mechanism matches F1's. Whitening raises the profile's participation ratio
from 21.2 to 97.6. It adds no information; it redistributes variance
so that more independent directions become usable, which is exactly what
retrieval rewards.

### The batch confound, and why the headline survives

Sequence clusters are **not** independent of library batch: 11.2% of
multi-member MMseqs2 clusters sit entirely within one library batch, against
1.5% expected if batches were assigned at random
(200 permutations, sd 0.29%) — a
**7.6x enrichment**, p < 0.005.
Homologous genes were cloned onto the same plates.

That matters because the batch-only predictor is strong in the corrected space:

| stage | raw | z | resid_z |
|---|---|---|---|
| featselect | 0.0001 | -0.0184 | -0.0003 |
| sphering | 0.0935 | 0.1296 | -0.0005 |
| harmony | 0.0379 | 0.0799 | -0.0002 |

Knowing only which library batch a construct sits on predicts its whitened
profile nearly as well as the sequence model does. The decisive test is whether
the sequence model is riding on that. It is not:

| stage | z_scored | batch_removed | cost |
|---|---|---|---|
| featselect | 0.0874 | 0.0848 | -2.9% |
| sphering | 0.1434 | 0.1370 | -4.5% |
| harmony | 0.1426 | 0.1387 | -2.7% |

Removing library-batch structure costs the frozen stage-6 configuration
**2.7%** of its advantage (paired p = 0.0013).
Batch and sequence carry overlapping but largely independent information about
the profile. This is the most serious confound available against the study's
central result, and the result survives it.

## F3 — per-construct noise weighting

F0 established that replicate depth is effectively constant (99.5% of
constructs have exactly 5 wells), which kills the lever that makes PING-style
shrinkage interesting and reframes this as a test of per-construct variance
weighting alone. Scored against the frozen endpoint, evaluation target held
fixed.

| arm | advantage |
|---|---|
| median | 0.1432 |
| mean | 0.1428 |
| shrunk_perconstruct | 0.1428 |
| shrunk_constant | 0.1412 |

- per-construct shrinkage vs plain median: **-0.00041 (-0.29%)**, paired p = 0.74
- per-construct vs the degenerate constant filter: +0.00152 (+1.08%), paired p = 0.014

**The prediction recorded before running was "no material effect", and that is
the result.** The per-construct machinery is detectable against the constant
filter (p = 0.014) and immaterial in size (~1%), twenty times below the
E0(b) bar. Under E0(c) it is kept and reasoned from, not discarded: it tells us
the consensus median is already close to the best point estimate these five
replicates support.

## F4 — does predicted phenotypic magnitude track measured toxicity?

**The pre-registered prediction was that it would not. That prediction is
falsified.** Predicted magnitude tracks ToxSynFilter depletion at Spearman
-0.1818
(p = 2.7e-24, n = 3,080), AUC
0.5731 against the binary call,
with a clean shuffled control and no length confound.

F4 also recorded that a positive result "would need its own explanation before
it could be believed". Here it is, and it is mundane.

| representation | direct | via_ORF_model |
|---|---|---|
| amino acid composition | 0.4297 | 0.2925 |
| physicochemical (21-d) | 0.3397 | 0.2545 |
| ESM-2 mean+var | 0.1163 | 0.1818 |

Predicting the measured depletion **directly** from amino acid composition
gives |rho| = 0.430. Routing the same sequences through the ORF Cell
Painting model and reading off predicted phenotypic magnitude gives
0.292 for the same representation and 0.182 for ESM-2. A single
descriptor — total charged fraction — reaches
0.250 on its own.

The correlation also *strengthens* as the ridge is regularised toward
flatness (0.079 at alpha = 1 rising to
0.182 at alpha = 1e5), which is the opposite of what
transferred morphological knowledge would do.

**Verdict.** There is a real, highly significant relationship, and it is
compositional. Charged, low-entropy peptides deplete in a pooled prokaryotic
screen, and the same composition shifts the ORF model's predicted magnitude.
The Cell Painting detour is a lossy composition detector: it destroys about a
third of the signal that counting residues retains. No morphological knowledge
transfers here.

Hydrophobicity, the common cause proposed before the test, is **not** the
mediator: residualising on `gravy` alone leaves the correlation essentially
unchanged (-0.1774). Charge and
compositional entropy are.

One caveat stated plainly: the direct arm is cross-validated with random folds
over designs that may share sequence similarity, so 0.430 is an upper
bound. It would fall under similarity-aware splitting. The comparison against
the detour is unaffected — the detour never sees a toxicity label at all.

## What Addendum F changes

- The study's central result is **more robust than it was**, having survived
  the batch confound, and is **conservative**, since the uncorrected profile
  scores 41% lower.
- The phenotype is **effectively ~21-dimensional**, not 722-dimensional, which
  is the structural reason R² was never the right endpoint.
- No stain can be dropped from a future experiment.
- Two more instruments are ruled out: shrinkage, and predicted magnitude as a
  toxicity proxy.
- Nothing here raises the effect size. The headline is unchanged.

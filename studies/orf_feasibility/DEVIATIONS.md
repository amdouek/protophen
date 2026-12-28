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

---

# Addendum A — pre-specification of the three follow-up arms

**Date:** 2026-12-26
**Status:** written *before* the activity gate finished, before any residue-level
model was trained, and before any construct-class annotation was joined to any
result. Nothing in this section was chosen after seeing an outcome.

The primary study (README §1–9) is complete and reported. These three arms were
named in `RESULTS.md` as loose ends. They are specified here so that the analysis
choices are on record ahead of the numbers, in the same spirit as the original
pre-registration.

---

## A1 — Activity-gated re-analysis

Pre-specified in README §3 and already written as `scripts/05_activity_gate.py`;
deferred only for compute. No design change. The gate is replicate-retrieval mAP
(copairs), FDR 0.05, null_size 1000.

**Interpretation is bounded by D3.** The gate is a *sensitivity arm*. Because
replicates share a well position, the gate can be inflated by residual position
effect. Therefore:

- The ungated whole-library result stays the headline.
- A gated result is reported as a *contrast*, not a replacement.
- **Pre-specified expectation:** gating should *raise* retrieval, because
  inactive constructs have no signal to predict and act as label noise. If
  gating does **not** raise retrieval, that is evidence the effect is not
  carried by the phenotypically active subset, and must be reported as such.
- **Pre-specified failure mode:** if the active fraction comes out far above the
  published ~56% ORF expectation, treat that as position confounding showing
  through, and down-weight the gated arm accordingly.

---

## A2 — Residue-level attention probe (Protify replication)

**Question.** Protify (bioRxiv Nov 2026) reports that mean-pooled pLM probes
collapse under homology control (best R² 0.039) while a residue-level
transformer probe recovers R² 0.248. Our pooled ESM-2 probe *did not* collapse.
Is our signal the same information Protify's residue-level probe recovers, or a
different, pooling-robust quantity?

This is an **orthogonality test**, not a bid for a better model.

**Design, fixed now:**

- Representation: ESM-2 650M final-layer residue embeddings, `<cls>`/`<eos>`
  masked out, stored fp16, **sequence cap 1024 residues** (97.7% of constructs
  untruncated, 98.8% of all residues retained; 1024 is ESM-2's native context).
- Probe: single-head additive attention pooling (learned query over residue
  keys) → linear head to 722 outputs. Deliberately minimal, so that the only
  difference from the ridge arm is *how residues are pooled*.
- Splits: the identical fold assignments already written to
  `results/splits/splits.csv`. No re-clustering, no re-splitting.
- Controls: the same shuffled-label and global-mean controls, refit per fold.
- Metrics: **both** retrieval (primary, for comparability with the main study)
  **and** per-feature R² (secondary, for comparability with Protify).

**Pre-specified readings of the outcome:**

| Result | Reading |
|---|---|
| Attention probe ≫ ridge on R², similar on retrieval | Protify's effect is real and largely *orthogonal* to ours; pooling destroys a distinct, R²-visible component. Strongest case for the project. |
| Attention probe ≈ ridge on both | Our signal and Protify's are the same information; pooling is not the bottleneck in this task. |
| Attention probe < ridge | Over-parameterised for n≈9,400 training constructs. Report as a negative result; do **not** tune to rescue it. |

**Budget is fixed in advance:** one architecture, one learning rate schedule,
early stopping on an inner validation fold carved from training clusters only.
If it underperforms, that is the result. We are not permitted to search
architectures until it wins — that would convert an orthogonality test into a
leaderboard entry.

---

## A3 — Which constructs carry the signal

**The hazard, stated first.** Ontological enrichment among well-predicted
constructs does **not** imply those constructs matter more to cellular response.
At least four alternatives produce the same enrichment:

1. **Class imbalance** — a large class has a tighter sampling distribution and
   is easier to retrieve for purely combinatorial reasons.
2. **Length confounding** — protein length is visible to every representation
   including `length` alone, correlates with expression burden, and correlates
   with GO class (e.g. TFs and cytoskeletal proteins are long; secreted
   proteins are short).
3. **Phenotypic magnitude** — classes that produce large morphological
   departures are easier to retrieve regardless of sequence predictability.
4. **Annotation bias** — well-studied classes have denser GO annotation, and
   well-studied genes are over-represented in ORF libraries.

**Classes fixed now, before any annotation is joined.** Seven, chosen for
mechanistic interpretability and non-overlap, not for expected effect:

| # | Class | GO term |
|---|---|---|
| 1 | Membrane | GO:0016020 |
| 2 | Extracellular / secreted | GO:0005576 |
| 3 | Nucleus | GO:0005634 |
| 4 | Mitochondrion | GO:0005739 |
| 5 | DNA-binding transcription factor | GO:0003700 |
| 6 | Kinase activity | GO:0016301 |
| 7 | Cytoskeleton | GO:0005856 |

Classes are **not** mutually exclusive; each is tested independently as a binary
annotation. No class is added or dropped after seeing results.

**Test, fixed now.** For each class, on held-out predictions from the
homology-disjoint split only:

1. Statistic = mean `rank_pct` of in-class constructs minus mean `rank_pct` of
   out-of-class constructs.
2. **Null is the shuffled-label control on the identical split**, not a
   permutation of class membership alone. This absorbs any class-specific
   baseline retrievability that exists independently of sequence.
3. **Length adjustment is mandatory, not optional.** The statistic is
   recomputed after residualising `rank_pct` on log sequence length. Both the
   raw and length-adjusted effects are reported side by side. A class effect
   that does not survive length adjustment is reported as length, not biology.
4. Multiple testing: Benjamini–Hochberg across the seven classes.
5. Minimum class size 200 constructs; smaller classes are reported as
   underpowered rather than tested.

**Nothing in this arm licenses a mechanistic claim.** The most it can support is
"the effect is not uniform across protein classes, and the non-uniformity is not
explained by length". Mechanism requires perturbation, which this study does not
have.

---

## A3-note — GO ancestor propagation (correctness fix, pre-outcome)

**Date:** 2026-12-26
**Stage:** after class sizes were counted, before any class was joined to any
model output. No effect estimate had been computed.

mygene.info returns *direct* GO annotations. GO is a DAG and annotation is
transitive: a gene annotated to GO:0004672 (protein kinase activity) is, by the
ontology's own semantics, annotated to GO:0016301 (kinase activity). Using
direct annotations alone therefore undercounts every parent class in A3 — and
undercounts them *non-uniformly*, because some branches are curated more
specifically than others. That is bias pointing straight at the comparison A3
exists to make.

`10_annotate.py` now closes the transitive closure over `is_a` and `part_of`
using `go-basic.obo` (release 2026-07-26, 38,092 non-obsolete terms), expanding
161,579 direct annotations to 832,497.

Effect on class sizes:

| class | direct | propagated |
|---|---:|---:|
| membrane | 3,308 | 5,709 |
| nucleus | 4,160 | 4,713 |
| extracellular | 1,686 | 2,721 |
| cytoskeleton | 474 | 1,430 |
| mitochondrion | 1,236 | 1,353 |
| kinase | 118 | 716 |
| tf_dna_binding | 385 | 696 |

All seven classes now clear the pre-specified minimum of 200, so none is
dropped as underpowered. Under direct annotation `kinase` would have been
dropped — which is the clearest demonstration that this was a correctness fix
and not a result-driven choice: it was made while every outcome was still
unknown, and its only visible consequence at the time was to *add* a test to
the multiple-comparison burden rather than remove one.

The class list itself is unchanged from A3.

---

## A2-note — the observed outcome was not one of the three pre-specified readings

**Date:** 2026-12-26
**Stage:** after the five homology folds of the attention probe completed.

A2 enumerated three outcomes and their readings: probe ≫ ridge on R² with
retrieval similar; probe ≈ ridge on both; probe < ridge. The actual result is
none of these. It is the mirror of the first:

  * **Retrieval: probe better, in 5 of 5 folds.** rank_pct 0.3845 vs 0.4002,
    paired t = -8.11, p = 0.0013. top10 0.0267 vs 0.0215, p = 0.037.
  * **R^2: indistinguishable.** r2_median 0.0046 vs 0.0054 (p = 0.19);
    r2_mean 0.0088 vs 0.0076 (p = 0.35).

This is recorded as a deviation rather than quietly folded into the results
because a pre-specification that did not anticipate the observed pattern has, to
that extent, failed, and the reader is entitled to know which parts of the
interpretation were fixed in advance and which were formed afterwards.

**What was fixed in advance and held:** the architecture, the schedule, the
budget (one architecture, no tuning to rescue a loss), the splits, the controls,
and the decision to report both retrieval and R^2. No architecture search was
run. The probe was trained once per fold at the declared hyperparameters.

**What is post-hoc, and must be read as hypothesis rather than result:** the
explanation below.

R^2 here is per-feature variance explained, which is dominated by getting each
feature's magnitude right; retrieval depends on the *pattern* across the 722
features. The two can move independently, and here they did. Residue-level
attention improves the pattern without explaining more per-feature variance.

Consequence for the Protify question A2 was built to answer: **Protify's result
does not reproduce on this task.** Protify reports R^2 rising 0.039 -> 0.248 when
a residue-level probe replaces mean pooling. Here residue-level pooling buys no
R^2 at all. Note also that Protify's *pooled* baseline (0.039) is already
roughly eight times our *best* R^2 (~0.005). The limiting factor on this task is
therefore the target, not the pooling: Cell Painting morphology is simply far
less predictable from sequence than the stability and fitness endpoints Protify
measures, and no change of pooling moves that.

The retrieval gain is nonetheless real and pre-specified as the primary endpoint.
It is also a second, independent demonstration of the study's central
methodological point: an R^2-led analysis would have concluded the attention
probe added nothing, when on the primary endpoint it beat its matched control in
every fold.

**One honest asymmetry:** top-1 is nominally *worse* for the probe (5.6x chance
vs 6.4x) while top-10 and rank_pct are better. At these rates top-1 is 5-6
constructs out of 2,339 and is correspondingly noisy; no claim is made either
way. It is reported because it is in the table.

---

## A1-note — activity gate: a replacement backend, and a null that was wrong

**Date:** 2026-12-26

Two changes to `05_activity_gate.py`, recorded separately because one is an
engineering substitution and the other was a genuine statistical error caught
before any gated result was reported.

### (a) Backend

The copairs reference implementation ran for **two hours on 58,750 wells and
then died inside its multiprocessing pool**, leaving no output and no traceback
(only a leaked-semaphore warning at shutdown). It had reached 90% of its second
progress bar.

copairs performs full `lexsort`s over ~1.7e9 pairs. But average precision needs
only the *ranks of each well's handful of positives*, and a rank is a comparison
count, not a sort:

    rank(j) = 1 + #{k != i : sim(i,k) > sim(i,j)}

With ~4 positives per well that is ~4N comparisons per well instead of an
N log N sort, and the similarity matrix is one BLAS call. The replacement runs
the full cohort in **16 seconds**.

This is a substitution of implementation, not of definition, and it is only
admissible because it was checked rather than assumed. `--validate N` runs both
backends on the same subsample:

| wells | max abs diff | mean abs diff | wells differing >1e-9 | correlation | speed-up |
|---:|---:|---:|---:|---:|---:|
| 2,000 | 7.8e-06 | 4.7e-09 | — | 1.00000000 | 742x |
| 5,000 | 2.8e-06 | 1.0e-09 | 5 / 5,000 | 1.00000000 | 661x |

The residual is float32: copairs accumulates its 722-dimensional dot products in
float32, and where two wells are near-tied that ~1e-6 of error can swap their
ranks. A tighter threshold would be testing numpy's accumulation order, not
whether the two implementations compute the same quantity. The pass tolerance is
set to 1e-4 and the reason is written at the assertion.

### (b) The null was wrong, and the first gated number was discarded

The first corrected run reported **6.7% of constructs active** against a
published ORF-arm expectation of ~56%. That number was not reported anywhere and
is recorded here only so the record is complete.

The error: the null was built by resampling from the *observed* distribution of
average precision. That asks "is this construct better than a **typical**
construct" — a within-population comparison. When most constructs carry signal
the null is itself elevated, and the test will declare roughly a fixed small
fraction active no matter how strong the data are. The gate must ask "is this
construct better than **chance**".

The corrected null is combinatorial and uses no data at all. If a well's
positives were assigned at random their ranks would be a uniform random subset
of {1..M}; sorting them ascending gives

    AP = (1/k) * sum_t  t / r_t

so the null depends only on k and M. A construct of r replicates has k = r-1
positives per well and its null mAP is the mean of r such draws.

### Outcome, and the pre-specified consequence

With the corrected null: **9,423 / 11,704 constructs (80.5%) active** at
FDR 0.05.

A1 pre-specified this exact situation:

> **Pre-specified failure mode:** if the active fraction comes out far above the
> published ~56% ORF expectation, treat that as position confounding showing
> through, and down-weight the gated arm accordingly.

80.5% is far above 56%. The script now prints that warning itself. The gated arm
is therefore reported as a sensitivity contrast only, the ungated whole-library
result remains the headline, and no conclusion rests on the gate. This is the
pre-registration working as intended: the down-weighting rule was fixed before
the number existed, so it cannot be read as a reaction to an inconvenient result.

---

# Addendum B — testing A3's mechanistic hypothesis (pre-specified)

**Date:** 2026-12-26
**Status:** written before the analysis was run.

A3 reported that DNA-binding transcription factors are predicted better than
other classes, and `FOLLOWUPS.md` attached an interpretation: that the model has
learned something at the level of broad functional family rather than about
individual proteins, and that de novo designs — which share no lineage with
anything in training — therefore cannot benefit from it.

That interpretation was post-hoc and attached to a correlation. It is also
falsifiable with data already in hand, and it is the single claim that most
constrains what this project can become. So it gets tested rather than asserted.

It also needs refining. "De novo proteins belong to no family" is true of
sequence homology and misleading about mechanism: designs are modular and
built to do something, so a designed DNA-binder may present many of the features
a transcription factor presents without sharing its lineage. The question is
therefore not whether a protein *belongs* to a family but whether the model
needs to have *seen* that family, or whether family-like features suffice.

---

## B1 — Leave-one-class-out generalisation

For each pre-specified class with n >= 200, remove **every** member of that class
from training and test on its members.

Three conditions, all on the existing homology-disjoint folds, with the
retrieval pool held constant (predict every construct in the test fold, score
only the class members, rank against the full fold):

| condition | training set | purpose |
|---|---|---|
| `full` | fold f excluded | the normal case, as in A1/A3 |
| `class_removed` | fold f and *all* class members excluded | can the model generalise to an unseen class? |
| `size_matched` | fold f and an equally large *random* subset excluded | separates "class absent" from "less training data" |

**The size-matched arm is not optional.** Removing 695 transcription factors
also removes 695 training examples; without the matched control the comparison
cannot distinguish a mechanism from a sample-size effect, and would support
whichever conclusion the analyst preferred.

**Pre-specified readings:**

| Result | Reading |
|---|---|
| `class_removed` collapses toward chance, `size_matched` does not | Family-level recognition confirmed. The de novo ceiling is genuinely below the 21.9% headline and must be reported as such. |
| `class_removed` ~ `size_matched` | The model generalises to unseen classes; the A3 interpretation is wrong and is withdrawn. Materially strengthens the de novo case. |
| Both drop together | The effect is training-set size, not class identity. A3's interpretation is unsupported either way. |

Classes overlap (a protein may be both nuclear and a TF), so removing one class
removes members of others. Overlap is measured and reported per class, and no
class effect is interpreted without it.

## B2 — Degradation as a function of distance from training

For every held-out construct under the homology-disjoint split, the cosine
distance to its nearest *training* construct in ESM-2 space, against its rank
percentile. Binned, with per-bin counts and the shuffled control in each bin.

This is calibration, not a result in itself. Its purpose is to be the instrument
later applied to published de novo sequences: measure where those sequences fall
on the distance axis and read the expected performance off a curve fitted where
ground truth exists, instead of guessing.

**Stated in advance, because it will matter later:** ESM-2 was trained on natural
sequences, and idealised de novo designs frequently score as *more* natural than
natural proteins. Embedding distance may therefore **understate** the true
distribution shift — a design can sit close to the training manifold in ESM-2
space and still behave like nothing in it. Any future extrapolation along this
curve must report that as a bound, and should be accompanied by a direct measure
of idealisation rather than resting on distance alone.

---

## B-note — outcome, and B2's instrument does not work

**Date:** 2026-12-26

### B1 — family-level recognition is confirmed, but it is not the whole signal

Each condition corrected by its own shuffled control on the identical split,
because A3 established that within-class shuffled baselines are *not* at 0.500.
Advantage over chance, mean of 5 folds:

| class | n | full | size-matched | class removed | survives | p (class) | p (size) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tf_dna_binding | 695 | 0.1367 | 0.1325 | 0.0661 | 48% | 0.008 | 0.80 |
| membrane | 5,709 | 0.1128 | 0.0983 | 0.0624 | 55% | 0.002 | 0.037 |
| kinase | 716 | 0.1034 | 0.0908 | 0.0671 | 65% | 0.10 | 0.14 |
| mitochondrion | 1,352 | 0.1207 | 0.1126 | 0.0898 | 74% | 0.025 | 0.010 |
| extracellular | 2,718 | 0.1151 | 0.1023 | 0.0880 | 76% | 0.008 | 0.017 |
| nucleus | 4,709 | 0.1034 | 0.0939 | 0.0836 | 81% | 0.066 | 0.075 |
| cytoskeleton | 1,423 | 0.1080 | 0.1077 | 0.0878 | 81% | 0.002 | 0.96 |

Mean signal lost to removing the class: **31.2%**. Mean lost to removing an
equal number of *random* constructs: **7.9%**. The first pre-specified reading
therefore holds: this is a class effect, not a sample-size effect.

But the collapse is partial, and that matters more than the direction.
**68.8% of the signal survives for a class the model has never seen** (range
48-81%). Transcription factors — the one class that survived every adjustment in
A3 — are the *most* family-dependent of the seven, retaining only 48%.

Consequence for the de novo question. Scaling the headline advantage (0.109,
21.9% of the way from chance to perfect) by the mean surviving fraction gives
**~15% of the way from chance to perfect** for a functional class absent from
training. Lower than the headline, materially higher than zero. The claim in
`FOLLOWUPS.md` that de novo designs "cannot benefit" from this signal was too
strong and is withdrawn; the correct statement is that they lose roughly a third
of it.

(Without the shuffled correction the surviving fraction is 49% rather than 69%.
The corrected figure is the right one — it is the statistic A3 used, for the
reason A3 gives — but the uncorrected number is recorded so the sensitivity of
the conclusion to that choice is visible.)

### B2 — the distance curve fails as an applicability-domain instrument

B2 was specified as calibration: fit performance against distance-from-training
where ground truth exists, then read de novo sequences off the curve. **It does
not work, and the plan that depended on it is withdrawn.**

| decile | median NN distance | advantage |
|---:|---:|---:|
| 0 | 0.0074 | 0.1137 |
| 3 | 0.0175 | 0.1009 |
| 5 | 0.0243 | 0.1156 |
| 7 | 0.0354 | 0.1368 |
| 9 | 0.0666 | 0.0764 |

Spearman rho = +0.115 across deciles, p = 0.75. There is no monotone
relationship between cosine distance to the nearest training neighbour in ESM-2
space and retrieval performance; the best-performing decile is the *seventh*,
and the total spread (0.076-0.137) is smaller than the spread between protein
classes.

Two consequences, both of which point the same way:

1. **Embedding distance is the wrong notion of novelty for this task.** Class
   membership predicts performance (B1); nearest-neighbour distance does not.
   Measuring where de novo designs sit in ESM-2 distance space would therefore
   not have told us what it was proposed to tell us.
2. The calibrated range is 0.0013-0.1824 cosine, which is narrow. Even had the
   curve been informative, de novo designs would very likely fall outside it, so
   any reading would have been extrapolation beyond support.

**Therefore the structural/functional binning approach is the correct
instrument, not the distance approach.** Bin designs by inferred functional
character, map those bins onto the classes measured in B1, and quote the
class-specific surviving fraction. That is a defensible estimate grounded in a
measured quantity. The distance curve is retained in the outputs as the
published negative result it is.

---

# Addendum C — de novo transfer: binning, and a benchmark that can refute it

**Date:** 2026-12-26
**Status:** written before any de novo sequence was embedded, binned or scored.

The B-note concluded that functional class predicts model performance where
embedding distance does not, and proposed structural/functional binning as the
instrument for estimating performance on de novo designs. **That conclusion was
drawn from B1 and B2 on ORF data; it has not been tested as an instrument.**
This addendum specifies the test, and the test is built so the binning approach
can lose.

---

## C0 — Support check, first, because it may end the exercise

Measured before anything else, from sequence length alone:

| cohort | n | length (aa) |
|---|---:|---|
| ORF study (model support) | 11,694 | 43–1,935, median 353, p1 = 78 |
| Bits-to-Binders (CD20 binders) | 12,000 | exactly 80 |
| ToxSynFilter (BindCraft peptides) | 7,286 | ~20–49, median ~34 |

- 80 aa sits at the **1.13th percentile** of the ORF cohort (132 of 11,702 shorter).
- 34 aa is shorter than **every** construct in the ORF cohort (0 of 11,702).

**Pre-specified consequence.** ToxSynFilter is outside the model's length support
entirely. Any number produced for it is extrapolation beyond any data we have,
and it is therefore demoted to a *negative control* — a cohort where the
instruments are expected to fail — rather than a target for inference. If an
instrument reports confident, well-calibrated competence for ToxSynFilter, that
is evidence the instrument is broken, not that the designs are predictable.

Bits-to-Binders stays in scope but is flagged as extreme-tail.

---

## C1 — Two binning methods, both validated where truth exists

De novo designs have no GO annotation, so class must be inferred. Two methods,
run in parallel, neither assumed correct:

- **`knn_esm`** — k-nearest neighbours in ESM-2 space among GO-annotated ORF
  constructs, majority class. Cheap, needs no structures, and operates in the
  same space the model uses.
- **`foldseek`** — structural search against PDB/AlphaFold DB, class transferred
  from the best hits. Needs structures (ESMFold for designs without released
  coordinates). Slower, but it is the method that should work when sequence
  identity is absent, which is the de novo case.

**Both are validated on ORF constructs, where GO gives ground truth**, using the
existing homology-disjoint folds: assign a class to each held-out construct from
training constructs only, and report per-class precision, recall and the full
confusion matrix. A binning method whose class assignment is poor propagates
that error into every downstream estimate, so the assignment accuracy is
reported alongside any competence estimate, never separately.

---

## C2 — The competence benchmark (the part that can refute C1)

The quantity of interest is *competence*: for a protein the model has not seen,
how well will it be predicted? Five candidate instruments, scored head to head:

| instrument | prediction |
|---|---|
| `constant` | the global mean rank percentile — the floor every instrument must beat |
| `length` | from sequence length alone |
| `nn_distance` | from cosine distance to the nearest training neighbour in ESM-2 space (the B2 proposal) |
| `class` | from inferred functional class × its B1 surviving fraction (the binning proposal) |
| `combined` | all three features, one ridge model |

**Evaluated under two regimes**, both on held-out ORF constructs:

- **(a) class present** — the standard homology-disjoint split.
- **(b) class absent** — the leave-one-class-out predictions from B1. This is the
  regime that matches a de novo design, and it is the one that decides.

**Scoring, fixed now:** Spearman rho between predicted competence and realised
rank percentile, primary, on regime (b). Mean absolute error reported as
calibration. 5-fold, paired across instruments on identical splits. The winner
is the highest rho on regime (b); ties within 0.02 go to the simpler instrument.

**Pre-specified readings:**

| Result | Reading |
|---|---|
| `class` beats `nn_distance` and `constant` | The binning approach is the instrument. Proceed to de novo estimates, bounded by C0. |
| `class` ≈ `constant` | Binning adds nothing. The approach is withdrawn, as the distance approach already was, and we report that **no** instrument tested can estimate de novo competence from this data. |
| `length` dominates | The apparent class effect is length in disguise. Severe, because every de novo cohort here is at the extreme short tail — it would mean the instruments are keyed on exactly the axis where the designs are out of support. |
| `combined` ≫ all singles | Competence is multi-factorial; report the combined model and its feature weights rather than a single rule. |

**No instrument is carried forward to de novo designs unless it beats
`constant` on regime (b).** Beating a constant is a low bar, and an instrument
that cannot clear it has no claim on anything.

---

## C3 — What this cannot establish

Even in the best case, this framework estimates *how well our ORF-trained model
would rank a de novo design's morphological profile*. Nobody has run Cell
Painting on de novo designs, so there is no ground truth to check any such
estimate against. The output is a calibrated expectation with stated support
limits, not a validated prediction.

The two de novo datasets carry phenotypes, but neither is the right one:
ToxSynFilter measures growth depletion in *E. coli*, a different organism;
Bits-to-Binders measures CAR-T activity, a different endpoint. Any correlation
found against those is exploratory and is reported as such.

**The honest output of this addendum may be a specification for the experiment
that would settle it**, rather than an answer. That is an acceptable result.

---

## C-note — outcome: the binning approach wins the benchmark, and it is still weak

**Date:** 2026-12-26

### C0 held, and was independently corroborated

ToxSynFilter was demoted to a negative control before any analysis, on length
support alone (20-38 aa, shorter than every one of 11,694 ORF constructs). Its
k-NN class assignment then collapsed to **96.7% nucleus**, against a maximum of
48% for any single class anywhere in the ORF data. Two unrelated checks — one
pre-registered on sequence length, one empirical in embedding space — agree. No
estimate is issued for that cohort.

### C2 — the head-to-head, on the deciding (class-absent) regime

| instrument | Spearman rho | MAE | p vs constant |
|---|---:|---:|---:|
| combined | 0.1008 | 0.2511 | **0.0046** |
| class | 0.0842 | 0.2512 | **0.0048** |
| nn_distance | 0.0246 | 0.2521 | 0.39 |
| length | 0.0150 | 0.2522 | 0.65 |
| constant | 0 | 0.2521 | — |

`combined` scores highest but C2's tie-break ("ties within 0.02 go to the
simpler instrument") applies, since 0.1008 - 0.0842 = 0.0166. **The instrument
carried forward is `class`.**

This is the first pre-specified reading: the binning approach beats both
`nn_distance` and `constant`, so it is the instrument and the distance approach
stays withdrawn. On the class-present regime `nn_distance` is actually
*negative* (rho = -0.028) — worse than predicting a constant.

The binning method itself validates on ORF constructs: mean ROC AUC 0.852 over
the seven classes, best for transcription factors (0.972, 13x precision lift),
worst for cytoskeleton (0.788).

### The result that matters most is the effect size

**rho = 0.084 explains well under 1% of rank variance, and MAE improves from
0.2521 to 0.2512 — a gain of 0.0009.** The instrument clears the bar C2 set and
is still almost useless in practice. The per-design spread of estimates (0.124)
is more than twice the cohort mean (0.054), so individual design estimates carry
no information; only the cohort-level figure is meaningful.

### The de novo estimate

| | advantage over chance | % of the way to perfect |
|---|---:|---:|
| ORF whole library, homology split | 0.1090 | 21.9% |
| ORF constructs, class absent | 0.0494 | 9.9% |
| **Bits-to-Binders (12,000 designs)** | **0.0543** | **10.9%** |

Consistent with the independent B1 route (mean surviving fraction 68.8% applied
to the headline gave ~15%), and lower, because the binner places most of these
designs in nucleus and membrane rather than the classes that generalise best.

### The finding that constrains everything above

De novo designs sit **inside** the natural-protein manifold in ESM-2 space:

| cohort | median NN distance to ORF | beyond ORF 99th percentile |
|---|---:|---:|
| ORF (internal) | 0.0124 | — |
| Bits-to-Binders | 0.0292 | 2.3% |
| ToxSynFilter | 0.0178 | 0.1% |

ToxSynFilter peptides are barely further from natural proteins than natural
proteins are from each other, while being categorically outside the cohort's
length range. **ESM-2 distance is blind to the distribution shift that matters
here**, which is why `nn_distance` failed the benchmark and why any future
applicability-domain argument built on embedding distance should be distrusted.
This was flagged as a hazard in the B-note before it was measured.

### What this licenses, and what it does not

It licenses one sentence: *a de novo design of a functional class represented in
the ORF library is expected to retain roughly half the already-small
sequence-to-morphology signal, and we cannot presently say which designs will do
better than which.*

It does not license per-design triage, and C3 stands: nobody has run Cell
Painting on de novo designs, so none of this has been checked against ground
truth. The honest output of Addendum C is a specification for the experiment
that would settle it.

---

# Addendum E — structural binning, and a viability threshold

Lettered E, not D: D1-D3 already name the original deviations above.

Written 2026-12-27, before any structure was downloaded, folded or compared.
Adopts one methodological import from Oakes & Pachter (bioRxiv 2026.12.18.775337,
PING), discussed in E0.

---

## E0 — A viability threshold, and the rule that sub-threshold effects are kept

PING separates two questions that this study has so far answered together and
ad hoc: *which method wins*, and *is the winner good enough to act on*. They
pre-declare two thresholds a prediction must clear together to be called
viable. We adopt the practice, not their numbers, which are for a different
endpoint in a different modality.

Two thresholds are defined here. They apply from E1 onward.

### (a) Triage viability — is an estimate good enough to act on a single design?

A method is **triage-viable** only if it clears both:

1. **Magnitude.** Mean rank-percentile advantage over chance >= 0.25, i.e. at
   least halfway from chance to perfect retrieval.
2. **Resolution.** The standard deviation of per-design estimates is less than
   half the cohort mean advantage, so that an individual design's estimate
   carries information beyond the cohort's.

Where the study stands against this, as of Addendum C:

| | value | threshold | |
|---|---:|---:|---|
| ORF whole-library advantage | 0.1090 (21.9%) | >= 0.25 | **fail** |
| Bits-to-Binders per-design SD vs mean | 0.1239 vs 0.0543 (2.3x) | < 0.5x | **fail** |

Nothing produced so far is triage-viable, and the second failure is the worse
of the two: per-design spread is more than twice the cohort mean, so only
cohort-level statements are supportable. This is already the conclusion
recorded in the C-note; E0 only makes the bar explicit in advance.

### (b) Material usefulness — is an analytical intervention worth carrying forward?

Most of what we now do is not a new predictor but a change to the analysis: a
gate, a pooling scheme, a representation, a transformation. For these, a
separate and much lower bar:

An intervention is **materially useful** if, on the homology-disjoint regime,
it improves the primary endpoint by **>= 20% relative**, with consistent sign in
**>= 4 of 5 folds** and paired **p < 0.05**.

These numbers are calibrated so that past results land where our judgement
already placed them, which is stated plainly because it matters: this is a
**formalisation of judgement already exercised, not an independent test of it**.
Its value is for decisions not yet made.

| past intervention | relative change | verdict under (b) |
|---|---:|---|
| Activity gate (`esm2_mean`, top-1 over chance 7.2x -> 12.6x) | +75% | passes — but flagged, because gating changes the test set too |
| Attention probe vs matched ridge (advantage 0.0998 -> 0.1155) | +15.7% | fails, though p = 0.0013 |
| `class` instrument vs constant (MAE 0.2521 -> 0.2512) | +0.04% | fails decisively, though p = 0.0048 |

### (c) The standing rule: sub-threshold effects are kept

**A result that fails either threshold is recorded, reported and reasoned
from. It is not discarded, and failure is not treated as a null result.**

The reason is empirical rather than principled generosity. Every substantive
thing this study knows about the statistical shape of these data came from
effects far below any viability bar: that retrieval moves while R-squared does
not (A1/benchmark); that the paired design was needed to avoid a half-artefact
mitochondrial finding (A3); that embedding distance anti-predicts competence
(C2); that de novo designs sit inside the natural manifold while being out of
length support (C-note). None of those would have cleared a threshold. All of
them changed what we did next.

A threshold therefore governs **what we may act on**, never **what we may
learn from**. Reports must state both: the effect, and which thresholds it
fails.

---

## E1 — Does structure succeed where sequence identity fails?

C1 named structural comparison as the method that *should* work when sequence
identity is absent, and did not run it. This is that test.

### The question

De novo designs have no family lineage at the sequence level; that is why C1's
k-NN binning on ESM-2 embeddings is suspect for them even though it validates
at mean ROC AUC 0.852 on natural proteins. Structural similarity is the
standard recourse when sequence identity is gone. Does it actually bin better
on the regime where sequence binning is weakest?

### Materials

- **ORF structures:** AlphaFold DB human proteome, `UP000005640_9606_HUMAN_v6`.
  Predicted structures of *reference* proteins, not of the cloned constructs.
- **De novo structures:** ESMFold (`facebook/esmfold_v1`), folded locally.
- **Comparison:** Foldseek 11.b853a93, 3Di+AA structural alignment.

### ORF construct to AFDB structure mapping

AFDB is UniProt-keyed; our constructs are keyed on RefSeq transcript (D-series
rationale: keying on gene symbol mislabels the expressed protein). Rather than
an ID-mapping service, map **by sequence**, with MMseqs2 (already in use for the
splits): search each construct sequence against the AFDB entry sequences and
keep the best hit at **>= 95% identity and >= 90% coverage**.

This has the property we want: the match quality *is* the mapping quality, it
needs no external ID service, and constructs whose AFDB structure is of a
different isoform fail the threshold and are excluded rather than silently
mismatched. The number excluded is reported, not assumed small.

### Design

Identical in every other respect to C1, so that the comparison is paired:

- k = 25 nearest neighbours, as in C1.
- Vote weighted by **TM-score** (primary; scale-free and alignment-based),
  with foldseek E-value as a sensitivity arm.
- Validated on the **same homology-disjoint folds and the same constructs** as
  C1, restricted to constructs that have a qualifying structure.
- **C1's sequence k-NN is re-run on that same restricted subset**, so the
  head-to-head is on identical constructs and folds. Without this the
  comparison is between different test sets and means nothing.
- Metrics as in C1: ROC AUC, average precision, prevalence-matched
  precision / recall / F1 / lift.

### Pre-specified readings

1. **Structure beats sequence** — mean ROC AUC gain >= 0.03 with >= 5 of 7
   classes improving. C1's hypothesis is confirmed; structural binning is
   carried into the C2 competence benchmark and the de novo estimate is
   recomputed with it.
2. **Structure is equivalent** — within +/- 0.03. The two encode the same
   information for this task; ESM-2 already carries what structure would add.
   Reported and stopped.
3. **Structure is worse.** Checked against the predictor-mismatch control
   below before any conclusion is drawn.

Under the E0(b) bar, reading 1 is *materially useful* only if the gain is also
>= 20% relative on the primary endpoint. A gain that is real but smaller is
recorded as real and smaller.

### Controls, all pre-specified

- **Predictor mismatch.** ORF structures come from AlphaFold2, de novo from
  ESMFold. Fold a random 300 ORF proteins of length <= 500 with ESMFold and
  compare their foldseek similarity profiles against the AFDB originals. If
  ESMFold-to-AFDB similarity is systematically below AFDB-to-AFDB for the same
  pairs, the de novo application is confounded and its effect size is withheld
  or corrected, not reported as-is.
- **Shuffled labels.** Class labels permuted, binning re-run; expect ROC AUC
  0.5. Any departure indicates leakage through the fold structure.
- **argmax concentration.** As in C1, the ORF held-out argmax distribution is
  reported alongside the de novo one, because argmax over unbalanced multilabel
  is concentrated even on natural proteins. C1 recorded an error made by
  omitting this; it is not omitted again.
- **Confidence gate.** ESMFold mean pLDDT per design; designs below 70 flagged,
  with a sensitivity arm excluding them.

### A failure mode predicted in advance

ToxSynFilter peptides are 20-38 aa. ESMFold on peptides this short is expected
to return low-confidence, largely disordered predictions. **If mean pLDDT < 70
for more than half of ToxSynFilter, structural binning is declared inapplicable
to that cohort and no numbers are reported for it**, rather than reporting
numbers whose precision the structures do not support. ToxSynFilter is already
excluded from estimation on length support (C0); this would be a second,
independent reason.

### Scale, decided before results

If ESMFold throughput makes 15,084 designs infeasible on this hardware, the
cohort is reduced to a **random 3,000 Bits-to-Binders designs (fixed seed) plus
all of ToxSynFilter**. That decision is made on measured throughput alone,
before any binning result is seen, and the chosen n is recorded here.

### What E1 cannot establish

C3 stands unchanged. Structural binning, however it performs, is still
validated only against *natural* proteins and still predicts a quantity —
retrieval competence — that has never been measured for a de novo design.
Nobody has run Cell Painting on one. E1 can change which instrument we would
use; it cannot supply the ground truth that no instrument currently has.

---

## E1-note (a) — scale and units, recorded before any binning result

Two things fixed before the first structure was compared. Both concern how E1
is run, not what it found; no binning, retrieval or class result had been
computed when this was written.

### Scale revised upward, on throughput alone

E1 pre-specified a fallback to "a random 3,000 Bits-to-Binders designs (fixed
seed) plus all of ToxSynFilter" if full-cohort folding proved infeasible, with
the decision to rest on measured throughput alone.

The first throughput measurement, one sequence at a time, gave **1.86 s per
80 aa design**, putting the full 12,000 at ~6.2 h in one uninterrupted run,
which this environment cannot hold. The fallback was taken on that basis.

Folding four equal-length designs per batch then measured **0.46 s per
design** — 4x faster — which puts the complete 15,084-design cohort at ~1.9 h
across resumable chunks. The scale is therefore revised back up to the **full
cohort: all 12,000 Bits-to-Binders and all 3,084 ToxSynFilter designs.**

This stays inside the pre-specified rule: the decision rests on measured
throughput only, and was made before any binning result was seen. The 3,000
already selected under the fallback are a subset of the full cohort, so no
folding is discarded. Recorded because a scale decided in advance and then
changed is exactly the kind of move that should be visible rather than silent.

### pLDDT is on a 0-1 scale in this build

E1 sets a confidence gate at "mean pLDDT < 70". This `transformers` build
(5.27.1) emits pLDDT in **0-1 units**, not the conventional 0-100 — confirmed
independently in the PDB B-factor column, which ranges 0.2-0.7 rather than
20-70. The gate is therefore applied as **0.70**. The threshold is unchanged;
only its units are restated.

## E1-note (b) — a predicted failure mode is inverted (provisional)

E1 predicted, in advance, that ToxSynFilter's 20-38 aa peptides would fold to
low confidence and that structural binning would likely be inapplicable to that
cohort, with a gate declared so the cohort could be dropped cleanly.

The first structures invert this. On an initial handful, **ToxSynFilter folds
to high confidence (~0.8-0.9) and Bits-to-Binders to low (~0.59, below the 0.70
gate)**. In hindsight the direction is unsurprising — a short designed
amphipathic helix is precisely what a folding model predicts confidently, while
an 80 aa de novo binder has a tertiary fold it can be unsure about — but it is
the opposite of what was written down, and the prediction is recorded as failed
rather than reworded.

The consequence matters for E1: the gate was designed to drop the cohort that
is already excluded on length support, and instead it threatens the **primary**
cohort, the one carrying the de novo estimate. If most Bits-to-Binders designs
fall below 0.70, structural binning is unreliable precisely where we wanted it.

This note is **provisional** — it rests on six structures. It is written now,
before the full table exists, so that the prediction's failure is on the record
ahead of the number that settles it. Final confidence distributions, and what
they do to the gate, follow in the E-note.

---

## E1-note (c) — a crash, what it cost, and the scale criterion replaced

The machine ran out of memory and rebooted part-way through structure
acquisition. The session scratchpad is cleared by a reboot, so the predicted
structures, the ESMFold weights and the partial AFDB fetch went with it. No
analysis or result was lost, because none had been computed: the run was still
acquiring inputs. The gene-to-UniProt mapping survived, having been written
into `results/`, and is unchanged.

### Cause, as far as it can be attributed

ESMFold was being launched repeatedly in the background without confirming the
previous instance had exited, in float32 (~8.4 GB resident) on a 24 GB machine,
alongside concurrent download processes. Two resident instances would exceed
available memory on their own. Several "completed" notifications during that
period were most likely the OS killing the process under pressure, followed by
a relaunch. The crash is therefore attributable to how this was run, not to
ESMFold or to the data.

Three changes follow, and apply for the rest of Addendum E:

1. **Serialise.** Downloads and folding never run at the same time.
2. **fp16.** ESMFold is loaded in half precision (~4.2 GB), not float32.
3. **Durable output.** Structures and confidence tables are written under
   `results/structures/`, not the scratchpad, so a reboot costs nothing. The
   bulk `*_pdb/` directories are git-ignored; the small tables are not.

A fourth, unrelated to the crash: a bulk download was corrupted earlier by two
resume loops writing one file concurrently, which drove it *past* its own
expected size. One writer per file, always.

### The scale criterion is changed from throughput to sufficiency

E1 fixed the de novo cohort by a throughput rule, and E1-note (a) used that
rule to revise upward to the full 12,000 Bits-to-Binders designs. Throughput
was a poor criterion: it made the cohort a function of how fast the hardware
happened to be, and it has now been measured three times with three answers
(1.86 s/design, 0.46 s/design batched, and then not at all).

It is replaced by **statistical sufficiency**, which is the criterion that
should have been used. The de novo arm produces two quantities, and the
precision of both at n = 3,000 is far finer than anything that could change a
conclusion:

| quantity | SE at n = 3,000 | SE at n = 12,000 | effect sizes in play |
|---|---:|---:|---|
| class proportion | <= 0.0091 | <= 0.0046 | ~0.28 (65.6% nucleus vs ORF's 37.3%) |
| cohort competence mean | 0.0023 | 0.0011 | ~0.05 (the gap between estimation routes) |

Both are an order of magnitude below the differences being judged, and the
binding uncertainty in this arm is systematic, not sampling: whether predicted
structures of de novo designs mean anything, and whether the ORF reference is
the right comparison at all. Four times the designs does nothing about either.

**The cohort is therefore all 3,084 ToxSynFilter designs and a random 3,000
Bits-to-Binders at the seed already fixed.**

This reverses E1-note (a)'s revision, and the reversal is recorded rather than
quietly applied. Wall-clock cost is genuinely a reason it is welcome — under
serialisation the full cohort would cost about an extra hour — and that is
stated so the convenience is visible alongside the statistical argument. The
statistical argument is the one that decides it, and it would hold at any speed.

### ORF reference set reduced to 4,000 constructs

Separately, and before any structural result: AFDB delivers ~1.0 structure/s
here under rate limiting, and its bulk proteome tar delivers 0.47-1.15 MB/s
with repeated connection loss. Fetching structures for all 11,658 mapped
constructs is ~3 h of downloading.

The ORF reference is therefore a **random 4,000 constructs (seed 0)** of those
mapped, 3,797 distinct accessions. The head-to-head stays valid because it is
paired: E1 already requires C1's sequence k-NN to be re-run on exactly the
constructs and folds the structural arm uses. Reduced n costs precision in the
comparison, not its validity. Per-class counts fall to roughly a third of C1's
(for example tf_dna_binding ~240 of 695), which remains workable at k = 25 but
is a real loss of power and is reported as such.

---

## E1-note (d) — the primary structural arm is changed to a uniform predictor

E1 specified AlphaFold DB structures for the ORF side and ESMFold for the de
novo side. That pairing is abandoned as the primary arm. The reasons are both
practical and methodological, and the methodological one is the better reason.

### What was measured

| route | measured here |
|---|---|
| AFDB bulk proteome tar (5.18 GB) | 0.47-1.15 MB/s, repeated connection loss; ~2.4 h, and one download corrupted by concurrent resume |
| AFDB per-accession | burst ~5/s, then a sustained cap: 0.38 ok/s at 4 workers, 0.24 at 2, with 12-29% HTTP 429; ~2 h for 3,797 accessions |
| AlphaFold GCS mirrors | HTTP 403, not anonymously readable |
| ProstT5 via foldseek | weights 2.3 GB in 41 s; 0.67 s/sequence, Metal-accelerated; no per-structure download at all |

Fewer workers made the AFDB fetch *worse* (0.24 vs 0.38 ok/s), so the limit is
a global request-rate cap rather than a concurrency problem; there is no polite
configuration that goes faster.

### The methodological reason, which decides it

E1 already flagged that AFDB-for-ORF and ESMFold-for-de-novo mixes two
predictors, and required a control to measure whether that mismatch biases the
comparison. ProstT5 removes the confound rather than measuring it: **one
predictor, one structural alphabet, both sides.**

The primary structural arm is therefore **ProstT5 3Di for both the ORF
reference and the de novo designs**, compared with Foldseek structural
alignment.

### What this gives up, stated plainly

ProstT5 predicts 3Di *from sequence*, with a protein language model. The
structural representation is therefore sequence-derived, and this arm **cannot**
test the strong form of C1's claim — that experimentally grounded or
evolutionarily informed structure rescues binning where sequence identity is
absent. AlphaFold2 structures carry MSA information that sequence alone does
not; ProstT5 carries none.

What it does test is the weaker claim, which is still the one C1 actually rests
on for de novo designs: **does matching in a structural alphabet, by structural
alignment, beat cosine distance on mean-pooled sequence embeddings?**

Two things keep this honest. First, no de novo design in either cohort has an
experimental structure, so *every* route available here is predicted structure;
the choice was never between predicted and real. Second, the MSA information
AFDB would have added exists only on the ORF side — de novo designs have no
homologs to align — so that information was itself the source of the asymmetry.

### The AFDB arm is retained, reduced, as a cross-check

The ~390 AFDB structures already fetched are kept. They are not enough for a
powered binning comparison and will not be used for one. They are used for a
single narrower question: how far ProstT5's 3Di agrees with AlphaFold2-derived
3Di on the same proteins. That calibrates how much the primary arm gives up,
and it is reported whatever it shows.

E1's three pre-specified readings, its controls (shuffled labels, argmax
concentration) and the E0 thresholds all carry over to this arm unchanged.

---

## E1-note (e) — TM-score is unavailable on this arm; bit score replaces it

E1 specified that structural neighbours be ranked and weighted by **TM-score**,
chosen because it is scale-free and alignment-based.

ProstT5 predicts a 3Di *sequence*, not 3D coordinates. TM-align needs
coordinates, so TM-score cannot be computed on this arm at all. Foldseek's
TM-align alignment mode is likewise unavailable; the default 3Di+AA alignment
is used.

Neighbours are therefore ranked by Foldseek **bit score**. Two voting rules are
reported rather than one:

- **`struct_bits`** — neighbours weighted by bit score. The closest available
  expression of E1's stated intent.
- **`struct_unweighted`** — a plain mean over the k neighbours. This is the
  *identical* aggregation C1 used, so between `esm_seq` and
  `struct_unweighted` the only thing that differs is the similarity measure.

**The paired head-to-head turns on `struct_unweighted`**, because a comparison
in which both the representation and the weighting change cannot attribute a
difference to either. `struct_bits` is reported alongside it, not instead.

This is a forced substitution, not a preference: had the AFDB arm been
affordable it would have carried coordinates and TM-score with it. It is a
further cost of E1-note (d), recorded here so the two are not conflated.

---

## E-note — outcome: structure does not beat sequence, and the two disagree
## about de novo designs

All of Addendum E has run. Results below; three claims of mine are corrected,
one of them a correction to E1-note (e), written hours earlier in this addendum.

### E1 head-to-head, 3,968 ORF constructs, identical homology folds

| class | esm_seq | struct (unweighted) | struct (bits) | shuffled |
|---|---:|---:|---:|---:|
| tf_dna_binding | 0.9686 | 0.9589 | 0.9683 | 0.4976 |
| kinase | 0.8619 | **0.9167** | **0.9274** | 0.5152 |
| extracellular | 0.8428 | 0.7655 | 0.7920 | 0.5056 |
| nucleus | 0.8165 | 0.7678 | 0.8009 | 0.5008 |
| membrane | 0.8041 | 0.7729 | 0.7963 | 0.4990 |
| mitochondrion | 0.7927 | 0.7153 | 0.7398 | 0.5115 |
| cytoskeleton | 0.7309 | 0.7308 | 0.7554 | 0.5253 |
| **mean** | **0.8311** | 0.8040 | 0.8257 | 0.5079 |

Mean gain of structure over sequence: **-0.0271**, with **1 of 7** classes
improved. The shuffled-label control returns 0.5079, so the folds leak nothing.

**Pre-specified reading 2 (equivalent) is returned**, since |gain| < 0.03. That
reading is honoured, but it understates the direction: structure is worse in
6 of 7 classes. A sign test on 6/7 gives p = 0.125, so "worse" cannot be
claimed either. Equivalent-but-directionally-worse is the honest summary.

**C1's hypothesis is not supported.** C1 named structural comparison as the
method that should work *where sequence identity is absent*. These folds are
homology-disjoint at 30% identity — sequence identity is exactly what has been
removed — and mean-pooled ESM-2 still wins. Under E0(b) structural binning is
not materially useful: the change is negative, so it fails the 20% bar without
needing the fold-consistency or significance tests.

**The one real structural win is kinase** (+0.055 unweighted, +0.066 bits),
which is interpretable rather than incidental: the kinase fold is strongly
conserved and structurally distinctive where its sequence is not. It is the
only class where C1's reasoning holds.

### The AlphaFold cross-check overturns E1-note (d)'s central worry

3,339 structures were eventually fetched, and 3,267 of 3,525 constructs
(92.7%) passed the E1 >=95% identity / >=90% coverage gate, giving a 3,243
construct cohort — nearly the size of the main arm, so this is a powered
comparison rather than the calibration it was planned as.

| method | mean ROC AUC |
|---|---:|
| esm_seq | 0.8280 |
| prostt5 3Di | 0.7990 |
| **AlphaFold DB, bit score** | **0.7942** |
| AlphaFold DB, TM-score | 0.6542 |

**Real AlphaFold structures do not beat ProstT5-predicted 3Di (0.7942 vs
0.7990); they are equivalent, and both lose to sequence.** E1-note (d) argued
at length that moving to ProstT5 gave up MSA-derived information that AFDB
would have carried, and treated that as the real cost of the switch. On this
task it cost nothing measurable. The forced substitution was not a compromise.

### E1-note (e) was wrong about TM-score, and in the wrong direction

E1-note (e) recorded bit-score ranking as a *downgrade* forced by ProstT5
having no coordinates, and said that an affordable AFDB arm "would have carried
coordinates and TM-score with it" as though that were a loss.

With real coordinates in hand, TM-score ranking scores **0.6542** against bit
score's **0.7942** on the same structures, the same constructs and the same
folds. TM-score is far worse here, plausibly because it measures global fold
similarity, which for multi-domain proteins of varied length tracks size and
fold class rather than function, while Foldseek's 3Di+AA bit score retains
local and sequence-level signal.

E1 pre-specified TM-score as the primary ranking. Had that been followed, the
structural arm would have been crippled by the pre-registration itself. The
substitution that E1-note (e) apologised for is the reason this arm is
competitive at all.

### The finding with the largest consequence

The two binning methods validate **equivalently** on natural proteins
(0.831 vs 0.804) and then **disagree about de novo designs**:

| | top-class agreement |
|---|---:|
| Bits-to-Binders | 59.4% |
| ToxSynFilter | 45.4% |
| **overall** | **53.1%** (n = 5,272) |

On the same designs, sequence binning calls ToxSynFilter **96.6% nucleus**;
structural binning calls it **52.3% membrane / 45.2% nucleus**. C1's single
most striking de novo result does not survive a change of similarity measure.

This is not resolved by argmax concentration, which was checked: on held-out
ORF the two methods' argmax distributions are close to each other and to truth
(membrane 50.7% / 38.7% nucleus for structure, 48.9% / 41.0% for sequence,
against a true 56.7% / 26.1%).

**Equivalent validation on natural proteins does not license application to de
novo designs.** The C2 competence benchmark selected `class` — sequence
binning — as its winner, and that instrument is now known to be method-
dependent in precisely the regime it was built for. Both the C2 winner and the
de novo estimate that followed from it inherit this uncertainty.

### One place structure is better, and it is not binning

**22.5% of ToxSynFilter peptides and 3.9% of Bits-to-Binders designs have no
structural neighbour at all** in the ORF reference: Foldseek returns nothing
above threshold, so the method abstains rather than guessing.

That is an applicability-domain signal, and it is the one the C-note said we
did not have. ESM-2 cosine distance placed these same designs *inside* the
natural-protein manifold and so raised no flag; `nn_distance` failed the C2
benchmark outright. Structural matching declines to answer for a fifth of the
short-peptide cohort. Structure loses the binning comparison and wins the
question the binning comparison was a proxy for.

An artefact was caught here before it reached a result: designs with no
neighbour carry an all-zero score vector, and `idxmax` returns the first class
in the list, silently manufacturing a "membrane" assignment. Uncorrected it
inflated ToxSynFilter's membrane share from 52.3% to 63.0%. Those designs are
now marked unscored rather than binned.

### What Addendum E licenses

Structural binning should **not** replace sequence binning in the C2 pipeline;
it is equivalent-to-worse and costs far more to compute. Neither method's ORF
validation transfers to de novo designs, so no per-design class assignment from
either should be relied on. The abstention rate is worth carrying forward as a
genuine applicability-domain instrument, which is the first such instrument
this study has found that is not already known to fail.

---

## E1-note (f) — the pLDDT prediction resolved: E1 was right, my correction was wrong

The ESMFold run E1-note (b) was waiting on has been completed. Three things to
record: a precision bug, a sampling bias caught mid-analysis, and the outcome,
which refutes E1-note (b) and confirms E1's original prediction.

### fp16 is unusable in this build

E1-note (c) committed to loading ESMFold in half precision to reduce resident
memory. That fails outright. In fp16 every design raises `IndexError` inside
`compute_tm()`, which does
`(weighted == torch.max(weighted)).nonzero()[0]` — empty once half precision
puts a NaN in `weighted`, so the error is thrown before any structure is
written. The model is loaded in **float32**, and the safeguard against the
earlier crash is serialisation and one instance at a time, which is what it
should have been in the first place: precision was never the issue.

### An ordering bias, caught before it was reported

Designs are folded in length-then-id order, and Bits-to-Binders ids sort
lexicographically. The first 856 folded gave gate-pass 47.9% in their first
half against 66.1% in their second (Spearman rho = +0.115, p = 0.001): the ids
carry structure, so a prefix of them is not a random sample of the cohort.

A gate-pass figure was nearly reported off that prefix. Instead a **random
1,000 designs (seed 1)** were drawn from the 3,000-design cohort and folded in
full. The random sample shows no ordering effect (rho = +0.027, p = 0.393).
ToxSynFilter needs no such correction — all 3,084 were folded.

### Outcome

| cohort | n | mean pLDDT | median | p05 | p95 | **below the 0.70 gate** |
|---|---:|---:|---:|---:|---:|---:|
| Bits-to-Binders (random 1,000) | 1,000 | 0.638 | 0.668 | 0.372 | 0.798 | **54.6%** |
| ToxSynFilter (complete) | 3,084 | 0.674 | 0.683 | 0.546 | 0.766 | **59.5%** |

**E1's original prediction is confirmed.** E1 pre-specified: "If mean pLDDT <
70 for more than half of ToxSynFilter, structural binning is declared
inapplicable to that cohort." 59.5% of ToxSynFilter falls below the gate, so
the trigger fires as written, and **structural binning is declared
inapplicable to ToxSynFilter.**

**E1-note (b) is refuted.** It claimed, on six structures, that ToxSynFilter
folds to high confidence (~0.8-0.9) and Bits-to-Binders to low (~0.59), and
called the pre-registered prediction "failed" on that basis. ToxSynFilter's
true mean is 0.674, nowhere near 0.8-0.9. Six structures were not a cohort, the
note said so, and the note was still wrong to overturn a prediction on them.
The one part that survives is the *relative* ordering: Bits-to-Binders really
is lower than ToxSynFilter (0.638 vs 0.674, p < 1e-4).

E1 did not anticipate that the gate would catch **both** cohorts. At 54.6%,
Bits-to-Binders also fails it. Applied consistently, the pre-registered
confidence gate disqualifies structural binning for *every* de novo cohort
available to this study, not just the one already excluded on length support.

### Folding confidence and structural abstention are not the same signal

Designs that Foldseek abstains on have **higher** confidence, not lower
(ToxSynFilter: 0.698 abstained against 0.667 matched, Mann-Whitney p = 2e-29;
overall Spearman rho = -0.101, p = 6e-12, n = 4,666).

The direction is the right way round on reflection: a confidently folded de
novo design is a well-defined fold that resembles nothing natural, while a
low-confidence prediction yields a vague 3Di string that matches promiscuously.
Abstention is therefore not a restatement of "the structure is unreliable" —
it is closer to "the structure is real and unlike anything in the reference",
which is what an applicability-domain instrument should say. It strengthens
finding 15 rather than duplicating it. The correlation is weak (rho = -0.101)
and the Bits-to-Binders contrast is not significant on its own (61 abstentions,
p = 0.34), so this is a direction, not a calibrated measure.

### Status

The E1-note (b) item is closed. Pre-registration beat my revision of it, which
is the argument for pre-registration stated more plainly than any defence of
the practice would have.

## Addendum F — what morphology is predictable, and does transformation help?

Three items deferred when Addendum E took priority, now pre-registered together
because they share a fitting apparatus and must share a multiplicity account.

Lettered F, continuing from E. F0 records a property of the data that was
inspected **before** the designs below were fixed, because it determines whether
one of them is coherent at all; it is reported here rather than hidden because
looking at it first was a design decision, not a peek at a result.

### F0 — replicate depth is effectively constant, and this reframes F3

The shrinkage arm was proposed on the PING model, in which the empirical-Bayes
factor `tau^2 / (tau^2 + s^2)` shrinks each perturbation's profile toward the
global mean in proportion to its own noise, and noise falls as `1/n_c`. The
lever that makes this interesting in PING is **variable `n_c`**: perturbations
observed in few cells get pulled in hard, well-observed ones barely move.

That lever is dead here:

| replicate wells | constructs | share |
|---|---:|---:|
| 4 | 10 | 0.09% |
| 5 | 11,646 | **99.50%** |
| 10 | 48 | 0.41% |

CV of `n_c` = 0.064. `n_plates` is identical to `n_replicate_wells` for every
construct — one well per plate, so replicates are also the plate axis.

I flagged this risk when the arm was proposed, and it has materialised. The
consequence is specific, and F3 is reframed accordingly rather than quietly run
as proposed:

- A shrinkage factor built on a **pooled per-feature** variance `sigma_j^2 / n`
  is now a *constant per feature*, identical for every construct. Applied to an
  already-sphered profile it is a global diagonal reweighting — a per-feature
  Wiener filter. That is a far weaker claim than "empirical-Bayes shrinkage",
  and must not be reported under that name.
- A shrinkage factor built on a **per-construct** variance, estimated from that
  construct's own replicates, does still vary per construct and is a genuine
  adaptive transform. But with n = 5 it carries 4 degrees of freedom, so the
  variance estimate has a relative standard error of `sqrt(2/4)` = **71%**.

F3 therefore tests the second form only, and tests it as what it is: *does
per-construct, per-feature noise weighting beat the plain median consensus?*
It is not a test of variable replicate depth, because there is none.

---

### F1 — which aspects of morphology are sequence-predictable?

Every number in this study so far summarises the phenotype as a single
722-dimensional post-Harmony vector whose axes have no biological names.
"Sequence explains 22% of chance-to-perfect retrieval" is a statement about
that whole anonymous vector. It cannot say *what* is predicted.

The `..._featselect` profile is the same measurements one stage upstream, with
**named CellProfiler features** — compartment, measurement type and stain
channel all recoverable from the column name. This arm asks which of those the
sequence signal actually lives in.

#### Materials

- `profiles_wellpos_cc_var_mad_outlier_featselect.parquet` (ORF v1.0a) —
  named features, **not batch-corrected**.
- Identical constructs, identical homology folds, identical ESM-2 mean+var
  representation as the frozen stage-6 benchmark.

#### Stratification

Column names are parsed into three independent partitions:

1. **Compartment** — Cells / Cytoplasm / Nuclei.
2. **Measurement type** — AreaShape, Intensity, Texture, Granularity,
   Correlation, RadialDistribution, Neighbors, Location.
3. **Channel** — DNA, RNA, AGP, ER, Mito, plus channel-free (AreaShape).

A feature belongs to exactly one group within each partition. Groups with fewer
than 10 features are pooled into `other` and reported as such.

#### Design

Ridge from ESM-2 mean+var to the family-restricted profile, scored by retrieval
on the same homology-disjoint folds. The endpoint is the **rank-percentile
advantage**, `0.5 - rank_pct`, which has expectation 0 under chance at any
dimensionality and is therefore comparable across families of different size.

For cross-family comparison the target is **z-scored per feature on the
training fold**, so that cosine retrieval is not dominated by whichever family
happens to carry the largest-scale features. The un-z-scored arm is run as a
sensitivity check and is the one comparable to stage 6.

#### Controls, all pre-specified

- **Shuffled labels**, per family, on the identical split.
- **Dimension-matched null.** For each family of size k, 50 random draws of k
  features from the full profile. A family is called enriched only if its
  advantage exceeds the 97.5th percentile of its own size-matched null. This
  is the direct analogue of finding 6's equal-size random-removal control, and
  it is the only way to tell a real family effect from a feature-count effect.
- **Plate confound, three arms.** This profile is not batch-corrected and D3
  established that 99.4% of constructs occupy a single well position. Plate is
  therefore a live alternative explanation, and the following are run before
  any family result is interpreted:
  - a **plate-mean predictor** — predict each test construct's profile from the
    mean of its plate's *training* constructs, using no sequence at all;
  - **plate-cluster association** — mutual information between MMseqs2 cluster
    and plate, to establish whether homology folds are confounded with batch;
  - a **plate-residualised arm** — the family analysis repeated after removing
    the per-plate mean from every profile. **This is the decisive arm.** Any
    family effect that does not survive plate residualisation is reported as
    batch structure, not biology.

#### Pre-specified readings

1. **Localised** — one or more families exceed their size-matched null and
   survive plate residualisation. The signal has an anatomy; this is the first
   statement this study could make about *what* is predicted, and it bears
   directly on which stains a future experiment needs.
2. **Distributed** — no family exceeds its size-matched null. The signal is a
   weak global shift spread across all of morphology, consistent with a general
   cell-state or health axis rather than a specific structure. A negative result
   with real design consequences: it would mean no stain can be dropped.
3. **Batch** — families exceed the null before plate residualisation and not
   after. The apparent anatomy is plate structure, and the uncorrected profile
   is unusable for this question.

Under E0(b), a family is *materially* enriched only if its advantage is also
>= 20% above the size-matched null mean, with consistent sign in >= 4 of 5
folds. Sub-threshold enrichment is recorded and reasoned from, per E0(c).

---

### F2 — does batch correction create or destroy the sequence signal?

The three published stages `featselect` -> `featselect_sphering` ->
`featselect_sphering_harmony` are the same measurements under increasing
correction. Stage 6 used only the last. Running the identical benchmark on all
three, with identical constructs, folds and representation, asks whether the
headline effect is a property of the biology or of the correction pipeline.

This also serves F1: a family whose signal collapses along the ladder was
riding on batch, which is the same verdict as reading 3 by an independent route.

#### Pre-specified readings

1. **Signal rises along the ladder** — correction removes noise that was
   masking a real effect. The frozen headline is, if anything, conservative.
2. **Signal is flat along the ladder** — correction is neutral for this
   endpoint; the effect is robust to the processing choice.
3. **Signal falls along the ladder** — the uncorrected profile scores higher.
   This does **not** license reporting the higher number. It would mean the
   uncorrected profile contains predictable structure that correction removes,
   and the plate-mean and plate-residualised arms of F1 decide whether that
   structure is batch. The pre-commitment is explicit: **a higher number on the
   uncorrected profile is treated as a confound until proven otherwise**, never
   as an improvement.

---

### F3 — per-construct noise weighting (reframed by F0)

Does weighting each construct's consensus by its own replicate noise beat the
plain median? Per F0 this is a per-construct, per-feature variance weighting,
not a test of replicate depth.

- **Transform:** for construct c, feature j, with replicate wells
  `y_1..y_n`: shrink the mean toward the global feature mean by
  `w_cj = tau_j^2 / (tau_j^2 + s_cj^2)`, where `s_cj^2` is the within-construct
  variance over its replicates and `tau_j^2` is the between-construct variance
  of the consensus, both estimated **on training folds only**.
- **Variance stabilisation:** because 4 df gives a 71% relative SE, the
  per-construct variances are themselves shrunk toward the per-feature pooled
  variance before use, with the stabilisation weight reported.
- **Scored** on the frozen stage-6 endpoint, same folds, same representation,
  against the plain median consensus.
- **Controls:** shuffled labels; and a **constant-weight arm** using the pooled
  variance only, which is the degenerate per-feature Wiener filter F0 warns
  about. If the per-construct arm does not beat the constant arm, the
  per-construct machinery is doing nothing and must be reported as such.

**Prediction, recorded before running:** no material effect. The profiles are
already sphered and the consensus is already a median over 5 wells; the
headroom is small. Under E0(c) this is run and reported regardless.

---

### F4 — does predicted phenotypic magnitude track measured toxicity?

The one place this study has an external measured outcome on de novo designs.
ToxSynFilter carries an E. coli pooled-depletion effect size and a binary
toxicity call for 3,084 peptides.

- **Predicted magnitude:** the trained ridge is applied to each design's ESM-2
  embedding and the predicted profile's distance from the training mean,
  `||pred - train_mean||`, is taken as predicted phenotypic magnitude.
- **Test:** Spearman correlation against the continuous depletion effect, and
  AUC against the binary toxic call.
- **Secondary:** the same against predicted *competence* (`pred_advantage`),
  which answers a different question and is expected to be null.

#### Why this is expected to fail, stated before running

The endpoint is wrong in three independent ways: a prokaryote rather than
U2OS, membrane disruption rather than morphology, and 20-38 aa peptides that
C0 already excluded on length support. A positive result would therefore be
more surprising than a negative one and would need its own explanation before
it could be believed.

**It is run anyway** because an expectation is not a falsification, and because
this is the only measured de novo outcome available anywhere in the study. A
null result bounds how far the sequence-to-phenotype model generalises off its
training endpoint, which is worth having written down.

---

### Multiplicity, stated once for the whole addendum

This addendum adds four arms to a study that has already run eighteen analyses
on one dataset. The accounting that applies:

- Every reading above was written before the corresponding code was run.
- F1's family comparison is explicitly multiple — 3 partitions, ~16 groups.
  Family-level p-values are Benjamini-Hochberg corrected **within partition**,
  and the size-matched null is the primary instrument rather than the p-value.
- No arm here may restate the headline. The frozen stage-6 result stands as
  the reference; these arms qualify it or localise it, and any that appears to
  improve it is treated as a confound first (F2 reading 3).


## F-note — outcome: the signal is distributed, the headline survives, and a
## surprising positive turns out to be arithmetic

All four arms ran. Full tables and the figure are in
`results/report/STRATIFY.md` and `fig10_stratify.png`.

### F1 — pre-specified reading 2, more strongly than the reading anticipated

Reading 2 was "no family exceeds its size-matched null". The result is stronger
than that: **every one of the 24 named families falls *below* its null**, by
7.3% (Nuclei) to 32.5% (AGP+RNA).

It is also insensitive to the preprocessing arm. Families above their null
mean: **0 of 24 in all three arms** (z-scored, raw, batch-residualised), and 0
of 24 above the 97.5th percentile in each. Shuffled controls over all 375
family/arm/fold combinations centre on chance (mean +0.0015) and span -0.019 to
+0.018, with 85% inside +/-0.01 — the spread expected of a null at this test-set
size, and an order of magnitude below the family effects themselves.

The mechanism is redundancy. A coherent family measures overlapping things, so
its effective dimensionality sits far below its feature count, while a random
draw of the same size samples across compartments, channels and measurement
types. Effective dimensionality relative to a size-matched draw tracks
performance relative to the null at Spearman +0.47 (p = 0.019, n = 24).

That correlation is moderate, and the honest statement is that redundancy
explains **part** of the pattern and not all of it. Something beyond effective
dimensionality is also at work; this addendum does not identify it.

The number with the longest reach is incidental to F1's question: the
uncorrected 722-feature profile has a participation ratio of **21.2**. The
phenotype this study has been modelling all along is effectively ~21
dimensional. That is the structural reason R^2 was never the right endpoint
(finding 2), restated as a property of the data rather than of the metric.

### F2 — pre-specified reading 1, and the largest effect in the study is not ours

| stage | advantage | vs previous |
|---|---|---|
| featselect (uncorrected) | 0.0841 | — |
| sphering (whitened) | 0.1431 | **+70.2%, 5/5 folds, p = 3.7e-05** |
| harmony (stage 6) | 0.1432 | +0.0%, 1/5 folds, p = 0.98 |

Whitening is the **only intervention anywhere in this study to clear the E0(b)
materiality bar** — +70% against a 20% threshold. It is not one of ours. It was
already in the published JUMP pipeline when we adopted the profile, and stage 6
has been receiving its benefit without ever having measured it.

Harmony contributes nothing measurable to this endpoint, while being the step
that anonymises the feature names and so cost us the ability to ask F1's
question on the profile we actually use.

The mechanism is the same as F1's at a different scale: whitening raises the
participation ratio from 21.2 to 97.6. It adds no information. It redistributes
variance so more independent directions become usable, which is what retrieval
rewards and what R^2 does not see.

### A confound found, and a reading of my own that was wrong

Sequence clusters are not independent of library batch. **11.2% of multi-member
MMseqs2 clusters sit entirely within one library batch against 1.5% expected by
chance (200 permutations, sd 0.29%) — a 7.6x enrichment, p < 0.005.**
Homologous genes were cloned onto the same plates. Recorded in
`results/stages/confound_and_dimension.json`.

On the uncorrected profile the batch-only predictor scores +0.0001, and on that
evidence I recorded that "the batch confound does not materialise". **That
reading was wrong, because it was taken on the wrong profile.** In the whitened
space the batch-only predictor reaches +0.0935 (raw) and +0.1296 (z-scored) —
close to the sequence model's own +0.1431, using no sequence at all. Whitening
amplifies batch structure for the same reason it amplifies signal.

The decisive arm was therefore re-run where the frozen headline actually lives:

| stage | z-scored | batch removed | cost |
|---|---|---|---|
| featselect | 0.0874 | 0.0848 | -2.9% (p = 0.0020) |
| sphering | 0.1434 | 0.1370 | -4.5% (p = 0.0015) |
| harmony | 0.1426 | 0.1387 | **-2.7% (p = 0.0013)** |

**The headline survives.** Removing library-batch structure costs the frozen
stage-6 configuration 2.7% of its advantage. Batch identity and sequence carry
overlapping but largely independent information about the profile; the model is
not riding on batch. This is the most serious confound that can be raised
against the study's central result, and it is now tested rather than assumed.

Recorded as a process failure as much as a result: the pre-registration named
the plate-residualised arm "the decisive arm", and I first ran it only on the
uncorrected profile, where the confound it was designed to catch is invisible.
A control is only decisive if it is run where the claim lives.

### F3 — null, as predicted in advance

| arm | advantage |
|---|---|
| median (stage-6 baseline) | 0.14318 |
| mean | 0.14278 |
| shrunk_perconstruct | 0.14277 |
| shrunk_constant | 0.14124 |

Per-construct shrinkage versus the plain median: **-0.00041 (-0.29%), paired
p = 0.74.** The prediction recorded before running was "no material effect",
and that is the result.

Against the degenerate constant filter the per-construct machinery is
detectable (+1.08%, p = 0.014) and immaterial — twenty times below the E0(b)
bar. Variance-stabilisation prior df made no difference in any useful
direction (d0 = 0: 0.14392; d0 = 4: 0.14277; d0 = 20: 0.14196).

Under E0(c) this is kept rather than discarded, and what it says is worth
saying: with five replicate wells the median consensus is already close to the
best point estimate the data support. There is no headroom here to recover.

**Implementation decision, made during coding and recorded because it is not
neutral.** Shrinkage changes the target, so retrieval could be scored against
the shrunk test profiles or against the original medians. Scoring in the shrunk
space is partly tautological — shrinkage pulls test profiles together and
changes the geometry being retrieved in. The primary mode therefore holds the
evaluation target fixed at the original medians and varies only the training
target. Both are reported; the shrunk-target mode gives 0.1436 for the
per-construct arm, which changes no conclusion.

**Two further implementation decisions in F1**, neither pre-registered in this
detail: null draws inherit the alpha selected for their size-matched real
family, since the null asks about the feature subset rather than the
regularisation; and a supplementary `cross_channel_all` group pooling all 16
cross-channel correlation families is reported alongside the pre-registered
partitions, marked as supplementary.

### F4 — the prediction is falsified; the interpretation that would have
### mattered is not supported

Predicted phenotypic magnitude **does** track ToxSynFilter depletion:
Spearman -0.1818 (p = 2.7e-24, n = 3,080), AUC 0.5731 against the binary toxic
call, shuffled control clean at +0.004, and no length confound (partial
correlation on length unchanged at -0.1824).

F4 required that a positive result be explained before it could be believed.
The explanation is arithmetic:

| representation | predict depletion directly | via the ORF model |
|---|---|---|
| amino acid composition | **0.4297** | 0.2925 |
| physicochemical (21-d) | 0.3397 | 0.2545 |
| ESM-2 mean+var | 0.1163 | 0.1818 |

Counting amino acids predicts the measured depletion at 0.43. Routing the same
sequences through the ORF Cell Painting model and reading off predicted
magnitude gives 0.29 — the detour **destroys about a third of the signal**. A
single descriptor, total charged fraction, reaches 0.250 unaided.

Two further observations point the same way. The correlation *strengthens*
monotonically as the ridge is regularised toward flatness (0.079 at alpha = 1,
0.182 at alpha = 1e5), so it is largest exactly where the model has learned
least about morphology. And ESM-2 is the *worst* of the three representations
here, where a transfer-of-protein-knowledge account predicts it should be best.

**Verdict: a real relationship, and it is composition, not morphology.**
Charged, low-entropy peptides deplete in a pooled prokaryotic screen, and the
same composition shifts the ORF model's predicted magnitude. No morphological
knowledge transfers.

The hypothesised common cause was wrong in its specifics. I named
hydrophobicity before the test; residualising on `gravy` alone leaves the
correlation essentially untouched (-0.1774 from -0.1818). Charge and
compositional entropy are the mediators.

One caveat stated plainly: the direct arm is cross-validated with random folds
over designs that may share sequence similarity, so 0.43 is an upper bound and
would fall under similarity-aware splitting. The comparison with the detour is
unaffected, because the detour never sees a toxicity label at all.

The secondary test F4 specified — predicted *competence* against toxicity —
could not be run. The competence table covers Bits-to-Binders only;
ToxSynFilter was excluded from estimation at C0 on length support. Recorded as
unavailable rather than null.

### What Addendum F changes, and what it does not

- The central result is **more robust**: it survives the batch confound at a
  cost of 2.7%, with the confound shown to be real and strong in its own right.
- The central result is **conservative**: the uncorrected profile scores 41%
  lower, so no part of the headline is an artefact of correction.
- The phenotype is **effectively ~21-dimensional**, not 722.
- **No stain can be dropped** from a future experiment. The signal is thin and
  everywhere, and the combination beats any part.
- Two more instruments are ruled out: shrinkage, and predicted magnitude as a
  toxicity proxy.
- **Nothing here raises the effect size.** The headline is unchanged at
  R^2 ~ 0.006 and ~22% of chance-to-perfect retrieval.

The methodological lesson from F4 generalises beyond this study and is the
part worth keeping: a p = 2.7e-24 correlation produced by a trained model,
with a clean shuffled control and an obvious confound ruled out, was still
entirely explained by a baseline nobody had run.


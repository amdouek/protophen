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

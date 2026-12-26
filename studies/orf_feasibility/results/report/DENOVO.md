# Generalisation and de novo transfer

Pre-specified in `DEVIATIONS.md` Addenda B and C, both written before the
analyses ran. Outcomes, including one instrument that failed and one
claim withdrawn, are recorded there. Read it alongside this.

---

## B1 · Does the model need to have *seen* the family?

`FOLLOWUPS.md` claimed the model recognises functional families rather
than individual proteins, and that de novo designs therefore cannot
benefit. That was post-hoc and attached to a correlation, so it was
tested: remove **every** member of a class from training, and compare
against removing an equal number of *random* constructs.

| class | n | class present | random removal | class removed | survives |
|---|---:|---:|---:|---:|---:|
| tf dna binding | 695 | 0.1367 | 0.1325 | 0.0661 | 48% |
| membrane | 5,709 | 0.1128 | 0.0983 | 0.0624 | 55% |
| kinase | 716 | 0.1034 | 0.0908 | 0.0671 | 65% |
| mitochondrion | 1,352 | 0.1207 | 0.1126 | 0.0898 | 74% |
| extracellular | 2,718 | 0.1151 | 0.1023 | 0.0880 | 76% |
| nucleus | 4,709 | 0.1034 | 0.0939 | 0.0836 | 81% |
| cytoskeleton | 1,423 | 0.1080 | 0.1077 | 0.0878 | 81% |

**Mean signal lost to removing the class: 31.2%. Mean lost to removing an
equal number of random constructs: 7.9%.** It is a class effect, not a
sample-size effect.

But the collapse is partial, and that matters more than its direction:
**68.8% survives for a class the model has never seen.** The claim that
de novo designs "cannot benefit" was too strong and is withdrawn. They
lose roughly a third of an already small signal.

Transcription factors — the only class to survive every adjustment in A3 —
turn out to be the *most* family-dependent of the seven, retaining 48%.

![B1](fig7_loco.png)

---

## B2 · The instrument I proposed does not work

B2 was to calibrate performance against distance-from-training, then read
de novo designs off that curve. Across distance deciles, Spearman ρ =
**+0.115, p = 0.75**; the best-performing decile is the *seventh*, and the
whole spread (0.076–0.137) is narrower than the spread between classes.
There is no curve to read anything off. The plan was withdrawn.

---

## C · De novo cohorts

| cohort | n | length (aa) | assay |
|---|---:|---|---|
| Bits-to-Binders | 12,000 | 80 | human CAR-T function |
| ToxSynFilter | 3,084 | 20–38 | *E. coli* depletion |

**A data-quality note.** The ToxSynFilter table holds observed NGS reads,
not designed constructs: only 48% start with ATG and only 55% are stop-free
in frame 0, though the library's common prefixes all begin ATG. Picking
whichever frame reads longest would invent peptides the experiment never
expressed, so reads are kept only if they start ATG and are stop-free in
frame 0 — 3,187 of 7,286. The discard is unbiased with respect to phenotype
(27.5% toxic kept vs 28.2% discarded), and the retained toxic rate of 27.6%
reproduces the published ~30%.

### The finding that constrains everything else

| cohort | median distance to nearest ORF construct | beyond ORF 99th pct |
|---|---:|---:|
| ORF (internal) | 0.0124 | — |
| Bits-to-Binders | 0.0292 | 2.3% |
| ToxSynFilter | 0.0178 | 0.1% |

**De novo designs sit inside the natural-protein manifold in ESM-2 space.**
ToxSynFilter peptides are barely further from natural proteins than natural
proteins are from each other — while being shorter than *every one* of
11,694 ORF constructs. ESM-2 distance is blind to the distribution shift
that actually matters here. This was flagged as a hazard in Addendum B
before it was measured, and it is why the distance instrument failed.

---

## C1 · Binning, validated where truth exists

k-NN in ESM-2 space (k=25), neighbours drawn only from training
constructs. Validated against GO on held-out ORF constructs:

| class | ROC AUC | precision lift |
|---|---:|---:|
| tf dna binding | 0.972 | 13.0× |
| kinase | 0.894 | 9.3× |
| extracellular | 0.843 | 2.6× |
| nucleus | 0.833 | 1.7× |
| membrane | 0.829 | 1.4× |
| mitochondrion | 0.809 | 3.8× |
| cytoskeleton | 0.788 | 2.9× |

Mean ROC AUC **0.852**. The method works on natural
proteins — best for transcription factors, worst for cytoskeleton.

On designs it behaves differently. Taking the argmax class is concentrated
even on ORF data (membrane 48%, nucleus 37%), so concentration alone proves
nothing — but **ToxSynFilter collapses to 96.7% nucleus**, beyond anything
ORF data produces, and its neighbour votes are less decisive (median top
score 0.56 vs 0.70). Combined with its length exclusion, no estimate is
issued for that cohort.

---

## C2 · The benchmark, built so the binning could lose

Competence = how well the model will rank an unseen protein's profile.
Five instruments, fit on folds ≠ k and scored on fold k, under two regimes.
Regime (b), class-absent, is the one a de novo design is actually in.

| instrument | ρ (class absent) | MAE | p vs constant |
|---|---:|---:|---:|
| combined | 0.1008 | 0.2511 | 0.00456 |
| class | 0.0842 | 0.2512 | 0.00475 |
| nn distance | 0.0246 | 0.2521 | 0.387 |
| length | 0.0150 | 0.2522 | 0.649 |
| constant | 0.0000 | 0.2521 | — |

`combined` scores highest, but C2's tie-break (ties within 0.02 go to the
simpler instrument) applies, so **the instrument is `class`**. The binning
approach beats both the distance approach and the constant floor; on the
class-present regime `nn_distance` is actually *negative* (ρ = −0.028),
worse than predicting a constant.

![C2](fig8_competence.png)

### The effect size is the real result

**ρ = 0.084 explains well under 1% of rank
variance, and MAE improves from 0.2521 to
0.2512 — a gain of 0.0009.** The instrument clears
the bar and is still almost useless. The per-design spread of estimates
(0.1239) is more than twice the cohort mean
(0.0543), so individual design
estimates carry no information. Only the cohort figure means anything.

---

## The de novo estimate

| | advantage over chance | % of the way to perfect |
|---|---:|---:|
| ORF whole library, homology split | 0.1090 | 21.9% |
| ORF constructs, class absent | 0.0494 | 9.9% |
| **Bits-to-Binders (12,000 designs)** | **0.0543** | **10.9%** |

Consistent with the independent B1 route (68.8% surviving fraction applied
to the headline gave ~15%), and lower, because the binner places most of
these designs in nucleus and membrane rather than the best-generalising
classes.

## What this licenses

One sentence: *a de novo design of a functional class represented in the
ORF library is expected to retain roughly half of an already small
sequence-to-morphology signal, and we cannot presently say which designs
will do better than which.*

It does not license per-design triage. And C3 stands: nobody has run Cell
Painting on de novo designs, so none of this has been checked against
ground truth. Neither available dataset substitutes — ToxSynFilter measures
a different organism, Bits-to-Binders a different endpoint.

**The honest output of this round is a specification for the experiment
that would settle it**, which was named in advance as an acceptable result.

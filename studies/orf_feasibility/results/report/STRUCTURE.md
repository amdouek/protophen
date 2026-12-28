# Addendum E — structural binning

Pre-registered in `DEVIATIONS.md` E0/E1, with four notes recording changes made
before results and one (`E-note`) recording outcomes. Read it alongside this.

## The question

C1 named structural comparison as the method that *should* work where sequence
identity is absent — the de novo case — and did not run it. This runs it, paired
on identical constructs and identical homology-disjoint folds.

## Answer: it does not

| method | mean ROC AUC |
|---|---:|
| sequence (ESM-2 k-NN) | 0.8311 |
| structure, bit-weighted | 0.8257 |
| structure, unweighted | 0.8040 |
| shuffled control | 0.5079 |

Mean gain -0.0271, 1/7 classes improved.
Pre-specified reading: **2: equivalent**. Structure is worse in 6 of 7
classes, though a sign test on 6/7 (p = 0.125) cannot establish that either.

**Kinase is the exception** and the only place C1's reasoning holds: 0.8619 →
0.9167, a fold that is conserved structurally where its sequence is not.

## Real AlphaFold structures add nothing

3267/3525 constructs
(92.7%) passed the E1 identity/coverage gate,
giving 3,243 constructs with real predicted coordinates.

| method | mean ROC AUC |
|---|---:|
| sequence | 0.8280 |
| ProstT5 3Di | 0.7990 |
| AlphaFold, bit score | 0.7942 |
| AlphaFold, TM-score | 0.6542 |

Two corrections follow, both to claims made earlier in this addendum.
E1-note (d) argued the switch to ProstT5 sacrificed AlphaFold's evolutionary
information; it cost nothing measurable. E1-note (e) treated bit score as a
forced downgrade from the TM-score E1 pre-specified; TM-score is in fact far
worse here (0.654 vs 0.794),
so following the pre-registration literally would have crippled this arm.

## The consequential result: equivalent validation, different answers

The two methods validate equivalently on natural proteins and then agree on
only **53.1%** of de novo designs (n = 5,272).

Sequence binning calls ToxSynFilter 96.6% nucleus; structural
binning calls the same designs 45.2% nucleus. C1's most
striking de novo result does not survive a change of similarity measure, and
argmax concentration does not explain it.

The C2 competence benchmark selected sequence binning as its winner. That
instrument is now known to be method-dependent in exactly the regime it was
built for, and the de novo estimate derived from it inherits the uncertainty.

## Where structure does win

**22.5% of ToxSynFilter peptides** and
**3.9% of Bits-to-Binders designs**
have no structural neighbour at all: the method abstains instead of guessing.

That is an applicability-domain signal, and it is the one the C-note said was
missing. ESM-2 cosine distance put these same designs *inside* the natural
manifold and raised no flag. Structure loses the binning comparison and wins
the question binning was a proxy for.

## Folding confidence: both cohorts fail the pre-registered gate

| cohort | n | mean pLDDT | median | p05 | p95 | below 0.70 gate | no structural neighbour |
|---|---|---|---|---|---|---|---|
| BitsToBinders (random 1,000 (seed 1)) | 1,000 | 0.638 | 0.668 | 0.372 | 0.798 | **54.6%** | **3.4%** |
| ToxSynFilter (complete cohort) | 3,084 | 0.674 | 0.683 | 0.546 | 0.766 | **59.5%** | **22.5%** |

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

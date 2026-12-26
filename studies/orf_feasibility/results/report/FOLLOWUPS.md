# ORF feasibility study — follow-up arms

Pre-specified in `DEVIATIONS.md` Addendum A, written before any of these
ran. Deviations from that pre-specification, including one outcome it
failed to anticipate and one statistical error caught mid-flight, are
recorded in the same file. Read it alongside this.

The primary study's headline is unchanged: ESM-2 mean+var reaches
**8.0× chance top-1** and rank percentile **0.391** on the whole library
under a homology-disjoint split.

---

## A1 · Activity gate

**9,423 / 11,704 constructs (80.51%) phenotypically active** at FDR 0.05.

That is far above the published ~56% expectation for the ORF arm, which is the failure mode A1 pre-specified:
it indicates the well-position confound of D3 showing through. **The gated
arm is therefore a sensitivity contrast, not a headline**, and the ungated
whole-library number stands.

Homology-disjoint split, paired across the same 5 folds:

| representation | ungated | gated | Δ rank pct | p |
|---|---|---|---|---|
| global mean | 1.0× / 0.500 | 1.0× / 0.500 | +0.0001 | — |
| length | 1.0× / 0.498 | 1.2× / 0.498 | +0.0001 | 0.028 |
| AA composition | 3.4× / 0.451 | 3.0× / 0.453 | +0.0014 | 0.024 |
| physicochemical | 3.8× / 0.441 | 3.2× / 0.438 | -0.0030 | 0.015 |
| ESM-2 mean | 7.2× / 0.394 | 12.6× / 0.368 | -0.0256 | 1.9e-05 |
| ESM-2 mean+var | 8.0× / 0.391 | 14.8× / 0.366 | -0.0244 | 2.2e-05 |

Gating roughly doubles the ESM-2 arms and does nothing for the cheap ones.
The constructs with no detectable phenotype were contributing label noise
that only the representation able to use real signal was losing to.

**Two qualifications.** The gate is inflated, as above. And gating changes
the *test* set as well as the training set — removing 19.5% of constructs
removes the hardest ones by construction, so part of the gain is
definitional. The gated and ungated figures are not measuring the same
thing and must not be swapped between.

![A1](fig4_gated.png)

---

## A2 · Residue-level attention probe (Protify orthogonality test)

Same ESM-2 650M final layer — pooled means recomputed from the residue
memmap reproduce stage 4 to 4e-05, so the *only* difference from the ridge
arm is how residues are pooled. Same splits, same controls. The probe
trains on 3 folds rather than 4 (early stopping needs a cluster-disjoint
inner fold), so ridge is refit on those same 3 folds for comparison.

| | attention | matched ridge | shuffled |
|---|---|---|---|
| **mean rank percentile** | **0.3845** | 0.4002 | 0.4994 |
| median per-feature R² | 0.0046 | 0.0054 | −0.0025 |

**Retrieval: the probe wins in 5 of 5 folds** (t = -8.11, p = 0.001255).  
**R²: no difference** (t = -1.59, p = 0.188).

**Protify's result does not reproduce here.** Protify reports R² rising
0.039 → 0.248 when a residue-level probe replaces mean pooling. Residue-level
pooling buys no R² at all on this task. Note also that Protify's *pooled*
baseline (0.039) is already ~8× our *best* R². The limiting factor here is
the target, not the pooling: Cell Painting morphology is far less
predictable from sequence than stability or fitness, and no pooling scheme
changes that.

The retrieval gain is nonetheless real, and it is the pre-specified primary
endpoint. It is also a second, independent demonstration of this study's
central methodological point: an R²-led analysis would have concluded the
attention probe added nothing.

Worth keeping: the probe at n=7,016 training constructs beats the pooled
ridge arm at n=9,355 from the main study (0.3845 vs 0.3907). Residue-level
pooling more than pays for 25% less training data.

### Does the probe leak more?

A reasonable worry: a residue-level model has far more capacity than ridge over a
2,560-d vector, so it may be exploiting homology the split was meant to remove.
It is not. Leakage penalty, measured as the fraction of signal lost going from
the random split to the homology-disjoint one:

| arm | random | homology | penalty | p |
|---|---:|---:|---:|---:|
| residue-level attention | 0.1242 | 0.1155 | 7.0% | 0.31 |
| mean-pooled ridge | 0.1075 | 0.0998 | 7.2% | 0.071 |

Indistinguishable, and both in line with the main study's 8.0%. The extra
capacity buys retrieval accuracy without buying leakage.

![A2](fig5_probe.png)

---

## A3 · Which classes carry the signal

**The naive analysis would have been wrong, and the pre-specified design
caught it.** Mitochondrial constructs have a raw model rank percentile of
0.3203 — by far the best of any class, and the obvious story. But their
*shuffled* control already sits at 0.4498: they are intrinsically easy to
retrieve for reasons unrelated to sequence. Within-class shuffled baselines
run from 0.450 to 0.538, not 0.500. Comparing raw per-class accuracy would
have reported an effect that is roughly half artefact.

Each class is therefore paired against its own shuffled control on the
identical split, then adjusted, then BH-corrected across the seven:

| class | n | raw | +length | +magnitude | final q |
|---|---:|---:|---:|---:|---:|
| tf dna binding | 695 | +0.0408 | +0.0394 | +0.0276 | 0.038 |
| extracellular | 2,718 | +0.0093 | +0.0102 | +0.0143 | 0.041 |
| mitochondrion | 1,352 | +0.0210 | +0.0219 | +0.0134 | 0.129 |
| membrane | 5,709 | +0.0057 | +0.0052 | -0.0006 | 0.907 |
| nucleus | 4,709 | -0.0080 | -0.0084 | -0.0067 | 0.211 |
| cytoskeleton | 1,423 | -0.0088 | -0.0099 | -0.0112 | 0.182 |
| kinase | 716 | -0.0121 | -0.0144 | -0.0199 | 0.112 |

**Protein length explains 0.02% of the variance** in model-minus-shuffled advantage (r = -0.015). The confounder one would worry about first is simply absent — consistent with `length` alone performing at exactly chance in the main benchmark. Phenotypic magnitude explains 3.31%.

**Only DNA-binding transcription factors survive every adjustment.**
Mitochondrion loses significance once magnitude is accounted for;
extracellular only *becomes* significant after adjustment, which should be
read as fragile rather than real.

**And the TF result argues against the de novo application, not for it.**
Homology-disjoint splitting removes sequence-similar homologs but does not
remove the *class*: DNA-binding domains are still represented in training.
The parsimonious reading is that the model has learned something at the
level of broad functional family — "this looks like a TF, expect a TF-ish
phenotype" — rather than something about individual proteins. De novo
designs belong to no family. The ceiling warning in `RESULTS.md` therefore
sharpens: the signal is not only small, part of it may rest on a mechanism
de novo proteins cannot benefit from.

No mechanistic claim is made or supported. The most this arm shows is that
the effect is not uniform across protein classes, and that the
non-uniformity is not explained by length or by phenotypic magnitude.

![A3](fig6_classes.png)

---

## What the three arms change

1. **The headline is unchanged.** Whole-library, homology-disjoint, 8.0×
   chance, p = 2.3e-05. Everything here is secondary to that.
2. **Retrieval over R² was decisive a second time.** It separated the
   attention probe from matched ridge where R² saw nothing. Two independent
   demonstrations now rest on that metric choice.
3. **The ceiling got lower, not higher.** The class analysis suggests part
   of the signal is family-level recognition, which de novo designs cannot
   supply. Promise enrichment and triage, not prediction.
4. **Pre-registration earned its keep three times:** the gate's
   down-weighting rule fired on its own terms; the paired class design
   caught an artefact that would otherwise have been a finding; and the
   one outcome the pre-specification failed to anticipate is on the record
   as such rather than quietly reinterpreted.

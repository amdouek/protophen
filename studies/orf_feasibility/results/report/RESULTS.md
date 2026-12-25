# ORF feasibility study — results

## Dataset

- **11,704 constructs** (10,250 genes, 10,690 transcripts)
- **722 features** (JUMP ORF v1.0a, wellpos→cc→var→mad→outlier→featselect→sphering→harmony)
- median 5 replicate wells per construct

## Splits

- 7,775 MMseqs2 clusters at 30% identity / 80% coverage
- 50.8% of sequences are singletons
- test constructs with a homolog in train: **45.0%** (random) vs **0.0%** (homology-disjoint)

## Retrieval (primary endpoint)

| representation | regime | top-1 | × chance | top-10 × chance | MRR | rank %ile | median R² |
|---|---|---|---|---|---|---|---|
| `global_mean` | random | 0.0004 | 1.00× | 1.00× | 0.0036 | 0.500 | 0.0000 |
| `global_mean` | homology | 0.0004 | 1.00× | 1.00× | 0.0036 | 0.500 | 0.0000 |
| `length` | random | 0.0005 | 1.20× | 1.08× | 0.0037 | 0.498 | 0.0000 |
| `length` | homology | 0.0004 | 1.00× | 1.08× | 0.0037 | 0.498 | 0.0000 |
| `aa_comp` | random | 0.0012 | 2.80× | 2.46× | 0.0067 | 0.450 | 0.0018 |
| `aa_comp` | homology | 0.0015 | 3.40× | 2.68× | 0.0067 | 0.451 | 0.0017 |
| `physchem` | random | 0.0019 | 4.40× | 2.80× | 0.0076 | 0.439 | 0.0018 |
| `physchem` | homology | 0.0016 | 3.80× | 2.58× | 0.0074 | 0.441 | 0.0015 |
| `esm2_mean` | random | 0.0038 | 9.00× | 6.32× | 0.0137 | 0.386 | 0.0079 |
| `esm2_mean` | homology | 0.0031 | 7.20× | 5.56× | 0.0122 | 0.394 | 0.0061 |
| `esm2_meanvar` | random | 0.0038 | 9.00× | 7.14× | 0.0147 | 0.381 | 0.0087 |
| `esm2_meanvar` | homology | 0.0034 | 8.00× | 6.06× | 0.0129 | 0.391 | 0.0065 |
| `aa_comp__shuffled` | random | 0.0004 | 1.00× | 1.00× | 0.0037 | 0.500 | -0.0000 |
| `aa_comp__shuffled` | homology | 0.0004 | 1.00× | 0.96× | 0.0036 | 0.500 | -0.0000 |
| `esm2_mean__shuffled` | random | 0.0004 | 1.00× | 0.92× | 0.0035 | 0.503 | -0.0019 |
| `esm2_mean__shuffled` | homology | 0.0001 | 0.20× | 0.76× | 0.0030 | 0.502 | -0.0018 |
| `esm2_meanvar__shuffled` | random | 0.0002 | 0.40× | 0.96× | 0.0033 | 0.500 | -0.0019 |
| `esm2_meanvar__shuffled` | homology | 0.0005 | 1.20× | 1.26× | 0.0041 | 0.498 | -0.0016 |
| `length__shuffled` | random | 0.0004 | 1.00× | 1.00× | 0.0036 | 0.500 | -0.0000 |
| `length__shuffled` | homology | 0.0004 | 1.00× | 1.00× | 0.0036 | 0.500 | -0.0000 |
| `physchem__shuffled` | random | 0.0003 | 0.80× | 1.08× | 0.0034 | 0.501 | -0.0001 |
| `physchem__shuffled` | homology | 0.0003 | 0.80× | 1.04× | 0.0035 | 0.500 | -0.0000 |

`rank %ile` is the mean percentile rank of the true profile; 0.500 is chance, lower is better.

---

## Statistical support

Paired *t*-tests across the 5 folds, each representation against **its own**
shuffled-label control, on `rank_pct`:

| representation | regime | Δ rank %ile | t | p |
|---|---|---|---|---|
| `aa_comp` | random | −0.0505 | −34.6 | 4.2e−06 |
| `aa_comp` | homology | −0.0487 | −20.9 | 3.1e−05 |
| `physchem` | random | −0.0614 | −53.6 | 7.3e−07 |
| `physchem` | homology | −0.0594 | −25.5 | 1.4e−05 |
| `esm2_mean` | random | −0.1165 | −53.7 | 7.2e−07 |
| `esm2_mean` | homology | −0.1084 | −39.0 | 2.6e−06 |
| `esm2_meanvar` | random | −0.1183 | −41.6 | 2.0e−06 |
| `esm2_meanvar` | homology | −0.1069 | −22.5 | 2.3e−05 |

ESM-2 vs physicochemical, homology-disjoint split: 0.3907 vs 0.4408,
t = −11.5, **p = 2.9e−06**.

Leakage penalty (random → homology), as a fraction of the signal above chance:

| representation | random | homology | penalty | p |
|---|---|---|---|---|
| `physchem` | 0.4392 | 0.4408 | +2.7% | 0.53 |
| `esm2_mean` | 0.3862 | 0.3939 | +6.7% | 0.085 |
| `esm2_meanvar` | 0.3813 | 0.3907 | +8.0% | **0.042** |

---

## What this means

**1. The answer is yes. Protein sequence predicts Cell Painting morphology, and
the signal survives strict homology control.**

ESM-2 mean+var reaches 8.0× chance top-1 retrieval and a mean rank percentile of
0.391 against a chance value of 0.500, with p = 2.3e−05 against its own shuffled
control, on a split where **no test protein has a ≥30%-identity homolog anywhere
in training**. The nulls are exactly calibrated — every shuffled arm and the
global-mean floor sit at 0.500 — so this is not a metric artefact.

ProToPhen's central assumption is therefore not refuted. It is, for the first
time, measured.

**2. The signal is real but small, and that is the number that matters for
planning.**

The best model gets 21.9% of the way from chance to perfect. Top-1 retrieval of
0.0034 means roughly 3 constructs in 1,000 are ranked first out of ~2,340
candidates. This is a weak prior, not a predictive model. Any proposal built on
this should promise *enrichment and triage*, not phenotype prediction.

And note the conditions under which that ceiling was measured: 11,704 **natural
human** proteins, fully in-distribution for ESM-2, delivered by clean
intracellular expression, with ~10× more training examples than any de novo
campaign could realistically produce. De novo designs are out-of-distribution,
exogenously delivered, and far fewer. 21.9% is an **upper bound** on what the
original ProToPhen design could have achieved, and the realistic figure is lower.

**3. Homology leakage is much smaller here than the pLM literature would
predict, and that is the most scientifically interesting result.**

Protify (Nov 2026) reported that mean-pooled pLM probes collapse to near-zero R²
once homology is controlled. We do not see a collapse: the penalty is 2.7–8.0% of
the signal, reaching significance only for `esm2_meanvar` (p = 0.042).

The most plausible reading is that morphological response is driven by properties
that generalise *across* family boundaries — bulk biophysics, localisation
propensity, expression burden — rather than by the family-specific function that
stability and activity benchmarks measure. If that holds, it is mildly
encouraging for transfer to de novo sequences, which have no family at all.
It is a hypothesis this study raises, not one it establishes.

**4. Choosing retrieval over R² was decisive.**

Median per-feature R² is 0.0065 for the best model under homology control, while
the same predictions retrieve at 8× chance. An R²-led version of this study would
have reported no signal and the project would have been abandoned on a metric
artefact. Conversely, a pooled-R² study could have reported something
flattering and meaningless. This is the methodological lesson to carry forward.

**5. ESM-2 earns its cost, but only ~2×.**

ESM-2 roughly doubles the physicochemical baseline (0.391 vs 0.441,
p = 2.9e−06), and 21 hand-computed scalars already deliver 3.8× chance. Gross
biophysics carries a substantial fraction of the obtainable signal, which is
worth knowing before anyone builds a pipeline around a 650M-parameter encoder.

---

## Caveats

- **Not yet gated on phenotypic activity.** These are whole-library numbers.
  Published expectation is ~56% of ORF genes are phenotypically active; the
  gated analysis should raise the effect and is pre-specified as the primary
  arm. See `DEVIATIONS.md` D3 for why the gate is treated as a sensitivity arm.
- **Ridge only.** No MLP or residue-level attention arm yet. Protify recovered
  R² = 0.248 with a residue-level transformer probe where pooling gave 0.039, so
  the pooled numbers here are plausibly a floor rather than a ceiling.
- **Scope, restated:** U2OS only, 48 h, one expression level per construct,
  natural human proteins, intracellular expression, all C-terminally V5-tagged.
  Nothing here speaks directly to exogenously delivered de novo protein.

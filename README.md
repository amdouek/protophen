# ProToPhen

**Project spec for predicting cellular responses to de novo-designed proteins.**

## Project status — 2026-12-27

**Rescoped brief.** The platform described below was built on an untested
assumption: that a protein's design parameters predict the cellular phenotype
it evokes. Since 2026-12-25 the work has been to test that assumption on the
most favourable data that exists — the JUMP-CP ORF arm, 11,704 natural human
proteins overexpressed in U2OS and profiled by Cell Painting — and then to ask
what, if anything, transfers to de novo designs. The framework code below
predates the rescope and has not yet been revised against it.

Study: [`studies/orf_feasibility/`](studies/orf_feasibility/).
Pre-registration: [`README.md`](studies/orf_feasibility/README.md).
Every deviation, failed instrument and withdrawn claim:
[`DEVIATIONS.md`](studies/orf_feasibility/DEVIATIONS.md).
Results: [`results/report/`](studies/orf_feasibility/results/report/).
Reproduce: [`run_all.sh`](studies/orf_feasibility/run_all.sh), which covers all
33 stages in five phases — `core`, `followups`, `denovo`, `structure`,
`stratify`. Every stage skips when its output exists, so an interrupted run is
re-invoked rather than restarted. `structure` is excluded by default: it needs
~10 GB of model weights, foldseek and mmseqs2, and several hours, and nothing
else depends on it.

**Headline.** Sequence carries real but very small information about the
phenotype overexpression evokes — about **22% of the way from chance to perfect
retrieval** under homology-disjoint splits, at **R² ≈ 0.006**. The premise is
not false. It is also not actionable at this effect size, and no existing
dataset can settle it for de novo proteins.

### Findings ledger

Each row was pre-specified before it ran. Negative results are kept.

| # | Question | Verdict | Key number |
|---|---|---|---|
| 1 | Does sequence predict ORF overexpression phenotype at all, homology-controlled? | **Yes, weakly** | ESM-2 mean+var: top-1 **8.0× chance**, rank %ile 0.391; shuffled control 0.500 |
| 2 | Is R² the right endpoint? | **No** | R² median 0.0065 while retrieval is 8× chance — retrieval moves, R² does not |
| 3 | Does restricting to phenotypically active constructs sharpen it? | **Inconclusive** | Gate calls 80.5% active vs published ~56%; gated 12.6× (p=1.9e−5) but the test set changes too |
| 4 | Is the signal the same thing Protify's residue-level probe models? | **No** | Attention probe 0.3845 vs matched ridge 0.4002 (5/5 folds, p=0.0013); R² unchanged (p=0.19). Protify's pooled-embedding collapse does not reproduce here |
| 5 | Which functional classes drive it? | **TF/DNA-binding, extracellular** | Survive length + magnitude adjustment at q=0.038 / 0.041; length explains 0.0% of variance |
| 6 | Does the model need to have *seen* the family? | **Partly** | Removing a whole class costs 31.2% vs 7.9% for equal-size random removal; **68.8% survives** |
| 7 | Can embedding distance-from-training predict per-design competence? | **No — withdrawn** | Spearman ρ = +0.115, p = 0.75 across deciles. My own proposed instrument; it failed |
| 8 | Can de novo designs be binned into ORF functional classes by sequence? | **Yes, on natural proteins** | k-NN binning validates at mean ROC AUC **0.852**, 4.94× precision lift (TF: 0.972, 12.96×) |
| 9 | Does that binning beat the alternatives as a competence estimator? | **Yes, and it is still nearly useless** | class ρ=0.084 (p=0.0048) beats distance (0.025, n.s.) and constant; MAE improves by 0.0009 |
| 10 | What does that predict for real de novo designs? | **~10–15% of chance-to-perfect** | Bits-to-Binders: 0.0543 advantage (10.9%); independent LOCO route gives ~15% |
| 11 | Does embedding distance flag designs as out-of-domain? | **No** | De novo median NN distance 0.0178–0.0292 vs ORF-internal 0.0124 — *inside* the natural manifold while categorically out of length support |
| 12 | Does structural binning beat sequence binning where sequence identity is absent? | **No** | Identical constructs/folds: sequence 0.831 vs structure 0.804 mean ROC AUC; worse in 6/7 classes. C1's hypothesis unsupported |
| 13 | Do *real* AlphaFold structures beat sequence-derived 3Di? | **No** | 0.794 vs 0.799 on 3,243 constructs — equivalent, both below sequence. TM-score ranking is far worse (0.654) than bit score |
| 14 | Do two binning methods that validate equivalently agree about de novo designs? | **No — the key result** | **53.1% top-class agreement.** Sequence calls ToxSynFilter 96.6% nucleus; structure calls it 52.3% membrane |
| 15 | Does anything flag de novo designs as out-of-domain? | **Yes, at last** | Structural matching **abstains** on 22.5% of ToxSynFilter and 3.9% of Bits-to-Binders designs — no neighbour above threshold |
| 16 | Do de novo designs fold confidently enough for structure-based methods? | **No, both cohorts** | Below the pre-registered 0.70 pLDDT gate: ToxSynFilter **59.5%** (n=3,084), Bits-to-Binders **54.6%** (n=1,000 random). E1's pre-specified trigger fires |
| 17 | Which aspects of morphology are sequence-predictable? | **None preferentially** | All **24** named feature families score *below* a size-matched random draw, by 7.3%–32.5%. Redundancy explains part of it (ρ=+0.47, p=0.019) |
| 18 | Does batch correction create or destroy the signal? | **Creates — and it isn't ours** | Whitening **+70.2%** (5/5 folds, p=3.7e−5); Harmony **+0.0%** (p=0.98). The only intervention in the study to clear the E0(b) bar was already in the published pipeline |
| 19 | Is the headline confounded by library batch? | **No — survives** | Sequence clusters are **7.6× enriched** within library batches (p<0.005), and batch alone scores +0.13 on whitened profiles, yet removing it costs the frozen result only **2.7%** (p=0.0013) |
| 20 | Does per-construct noise shrinkage beat the median consensus? | **No** | −0.29% (p=0.74). Replicate depth is effectively constant (99.5% have exactly 5 wells), which kills PING's lever before the test starts |
| 21 | Does predicted phenotypic magnitude track *measured* toxicity? | **Yes — and it's composition, not morphology** | ρ=−0.182 (p=2.7e−24) looks real, but counting amino acids predicts the same depletion at **0.43** directly vs **0.29** through our model. The detour destroys a third of the signal |

Cohorts: Bits-to-Binders (n=12,000, 80 aa, CAR-T readouts) and ToxSynFilter
(n=3,084, 20–38 aa, 27.6% toxic). ToxSynFilter was excluded from estimation —
shorter than every one of 11,694 ORF constructs — a call made on length support
before analysis and independently corroborated when its binning collapsed to
96.7% nucleus.

### What this currently licenses

- A de novo design of a functional class represented in the ORF library retains
  roughly **half** of an already small sequence-to-morphology signal.
- Nothing per-design. The spread of per-design estimates (0.124) is more than
  twice the cohort mean (0.054).
- No applicability-domain argument built on embedding distance (finding 11).
- **No per-design class assignment from either binning method** (finding 14).
  Equivalent validation on natural proteins does not transfer to designs, and
  the C2 competence winner (`class`) inherits that uncertainty.
- Structural abstention (finding 15) is the one applicability-domain instrument
  found so far that is not already known to fail — worth carrying forward.
- **No stain can be dropped** from a future experiment (finding 17). The signal
  is thin and spread across every channel, compartment and measurement type;
  the combination carries more than any part.
- The phenotype is **effectively ~21-dimensional**, not 722 — the structural
  reason R² was never the right endpoint.

### What it does not

Nobody has run Cell Painting on de novo designed proteins. Every number above
is an extrapolation from natural proteins — ToxSynFilter is the wrong organism,
Bits-to-Binders the wrong endpoint. **The output of this phase is a
specification for the experiment that would settle it**, which is the case for
generating that dataset rather than inferring around its absence.

### Open

- Nothing further in silico is expected to move the headline. Addendum F
  closed the last three candidates (findings 17, 20, 21) and the result did
  not shift: R² ≈ 0.006, ~22% of chance-to-perfect.
- Writing up finding 14 (methods result on extrapolation) as the contribution
  that travels furthest beyond this project.
- Repo: strip the serving/registry/monitoring layer, fix the 722-vs-1500
  feature-dimension constant, the leaky split helpers, and three `torch.load`
  calls missing `weights_only`.

### References

Everything this study drew on. Identifiers taken from the repository itself
(accessions, filenames, checkpoints, tool versions) are exact. Bibliographic
details were checked against public sources on 2026-12-28; anything that could
not be confirmed is marked **[unverified]** rather than guessed.

**Phenotypic data**

- Chandrasekaran, S. N. *et al.* JUMP Cell Painting dataset: morphological
  impact of 136,000 chemical and genetic perturbations. *Nature Methods* **21**,
  1114–1121 (2024). doi:10.1038/s41592-024-02241-6.
  The ORF arm is part of this paper, not a separate publication.
- Weisbart, E. *et al.* Cell Painting Gallery: an open resource for image-based
  profiling. *Nature Methods* (2024). doi:10.1038/s41592-024-02399-z.
- Bray, M.-A. *et al.* Cell Painting, a high-content image-based assay for
  morphological profiling using multiplexed fluorescent dyes. *Nature Protocols*
  **11**, 1757–1774 (2016).
- Dataset used: `cpg0016-jump`, `source_4` (Broad), ORF arm, profiles
  `ORF/v1.0a/` from the Cell Painting Gallery S3 bucket. Three rungs of the
  published correction ladder were used — `profiles_wellpos_cc_var_mad_outlier_featselect`,
  `..._sphering`, and `..._sphering_harmony` — 722 features each, 81,660 wells
  before filtering. Construct metadata: `jump-cellpainting/datasets`,
  `metadata/orf.csv.gz`.

**De novo design cohorts**

- Kosonocky, C. *et al.* Validation and analysis of 12,000 AI-driven CAR-T
  designs in the Bits to Binders competition. *Molecular Systems Biology* **22**,
  1688–1712 (2026). doi:10.1038/s44320-026-00246-1. Preprint:
  doi:10.64898/2026.03.03.709355. Data: `github.com/kosonocky/bits-to-binders`.
  Used here as the 12,000-design, 80 aa cohort (`b2b_12k_results.csv`).
- *Designing de-novo proteins with low host-cell toxicity through protein
  language model screening.* bioRxiv (2026). doi:10.64898/2026.12.04.771467.
  Source of the ToxSynFilter cohort (`toxsyn_7k_counts.csv`,
  `toxsyn_7k_deseq.csv`) via `github.com/wilkelab/ToxSynFilter`.
  **[unverified: author list.** `scripts/14_denovo_cohorts.py` records
  "Chang & Zhang"; this could not be confirmed and the repository sits under
  `wilkelab`. The title and DOI above are confirmed.**]**
- Pacesa, M. *et al.* BindCraft: one-shot design of functional protein binders.
  bioRxiv doi:10.1101/2024.09.30.615802. The ToxSynFilter peptides are
  BindCraft designs. **[unverified: journal version, if any.]**

**Methods adopted or tested against**

- Oakes, C. G. & Pachter, L. Pooled Gaussian Models for Single-Cell Inference
  and Prediction. bioRxiv (2026). doi:10.64898/2026.12.18.775337. Code:
  `github.com/pachterlab/OP_2026`. Source of the viability-threshold idea
  adopted as E0 and of the shrinkage arm tested as F3.
  **[unverified: posting date — sources give both 18 and 21 December 2026.]**
- *Protify: A Benchmarking Platform Revealing Task Dependence and Homology
  Leakage in Protein Language Model Evaluation.* bioRxiv (2026).
  doi:10.64898/2026.11.04.764373. Code: `github.com/Gleghorn-Lab/Protify`.
  Its finding that mean-pooled pLM probes collapse under homology-controlled
  splits while a residue-level transformer probe does not is the claim tested
  in Addendum A2 (finding 4), where it did not reproduce on this task.
  **[unverified: author list.]**
- Korsunsky, I. *et al.* Fast, sensitive and accurate integration of
  single-cell data with Harmony. *Nature Methods* **16**, 1289–1296 (2019).
  The final rung of the JUMP correction ladder; finding 18 measures its
  contribution here as nil.
- Smyth, G. K. Linear models and empirical Bayes methods for assessing
  differential expression in microarray experiments. *Statistical Applications
  in Genetics and Molecular Biology* **3**, Article 3 (2004). Source of the
  variance-stabilisation form used in F3.
- Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate.
  *Journal of the Royal Statistical Society B* **57**, 289–300 (1995).

**Models and tools**

- Lin, Z. *et al.* Evolutionary-scale prediction of atomic-level protein
  structure with a language model. *Science* **379**, 1123–1130 (2023).
  Both ESM-2 (`facebook/esm2_t33_650M_UR50D`, 1280-d, mean+var pooled to
  2560-d) and ESMFold (`facebook/esmfold_v1`) come from this work.
- van Kempen, M. *et al.* Fast and accurate protein structure search with
  Foldseek. *Nature Biotechnology* **42**, 243–246 (2024). Version used:
  `11.b853a93`. Source of the 3Di structural alphabet.
- Heinzinger, M. *et al.* Bilingual language model for protein sequence and
  structure (ProstT5). **[unverified: venue and year;** believed *NAR Genomics
  and Bioinformatics*, 2024**]**. Used via `foldseek databases ProstT5`
  (`prostt5-f16.gguf`) to predict 3Di from sequence.
- Steinegger, M. & Söding, J. MMseqs2 enables sensitive protein sequence
  searching for the analysis of massive data sets. *Nature Biotechnology*
  **35**, 1026–1028 (2017). Version used: `20.ae60e`. Used for the
  homology-disjoint splits (`--min-seq-id 0.3 -c 0.8`) and the AFDB mapping
  gate.
- Jumper, J. *et al.* Highly accurate protein structure prediction with
  AlphaFold. *Nature* **596**, 583–589 (2021).
- Varadi, M. *et al.* AlphaFold Protein Structure Database. *Nucleic Acids
  Research* **50**, D439–D444 (2022). Structures used: `model_v6`, human
  proteome `UP000005640_9606`. **[unverified: which database release note
  corresponds to v6;** the 2022 paper predates it**]**.
- Ashburner, M. *et al.* Gene Ontology: tool for the unification of biology.
  *Nature Genetics* **25**, 25–29 (2000). Annotations via `go-basic.obo`
  from the OBO Foundry.
- `pycytominer` — the profile-processing pipeline behind the JUMP correction
  ladder, including the `Spherize` step that finding 18 identifies as the
  single largest effect in this study. **[unverified: citation.]**
- Gene-to-UniProt mapping via `mygene.info`; sequences via NCBI E-utilities.
  **[unverified: citations for both.]**
- Python 3.12; `numpy` 2.5.5, `pandas` 3.1.2, `scipy` 1.18.1,
  `scikit-learn` 1.10.0, `torch` 2.15.0, `transformers` 5.27.1.

---

## Overview — original design (pre-rescope)

ProToPhen is an experimental-computational platform for:

1. **Extracting protein embeddings** from de novo designed sequences using ESM-2 and physicochemical features
2. **Processing Cell Painting phenotypic data** from high-content imaging experiments
3. **Training predictive models** that map protein sequence/structure to cellular phenotype
4. **Active learning** to intelligently select proteins for experimental characterisation


## Installation

```bash
# Clone the repository
git clone https://github.com/amdouek/protophen.git
cd protophen

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Optional extras
pip install -e ".[serving]"     # REST API and deployment
pip install -e ".[jumpcp]"      # JUMP-CP data access
pip install -e ".[full]"        # Everything!
```

## Quick Start
```python
from protophen import Protein, ProteinLibrary, ProtoPhenConfig

# Create a protein
protein = Protein(
    sequence="MKFLILLFNILCLFPVLAADNHGVGPQGAS",
    name="my_designed_protein",
    source="de_novo",
    metadata={"design_method": "RFdiffusion"}
)

print(f"Length: {protein.length}")
print(f"MW: {protein.molecular_weight:.1f} Da")

# Create a library
library = ProteinLibrary(name="my_designs")
library.add(protein)
library.add_from_fasta("additional_designs.fasta")

# Load configuration
config = ProtoPhenConfig.from_yaml("configs/default.yaml")
```

## Tutorials

Detailed tutorials are available as Jupyter notebooks in the `notebooks/` directory:

| Notebook | Description |
|----------|-------------|
| `00_jumpcp_exploration.ipynb` | Examine and curate the JUMP-CP pretraining data |
| `01_protein_embeddings.ipynb` | Extract ESM-2 and physicochemical embeddings |
| `02_phenotype_exploration.ipynb` | Process and explore Cell Painting data |
| `03_model_training.ipynb` | Train protein-to-phenotype prediction models |
| `04_active_learning.ipynb` | Intelligent experiment selection |
| `05_deployment.ipynb` | Serving and Deployment Infrastructure |


## Core Workflows

### Extract Protein Embeddings

```python
from protophen.data.protein import Protein, ProteinLibrary
from protophen.embeddings.esm import ESMEmbedder
from protophen.embeddings.physicochemical import PhysicochemicalCalculator
from protophen.embeddings.fusion import EmbeddingFusion

# Load proteins
library = ProteinLibrary(name="my_designs")
library.add_from_fasta("proteins.fasta", source="de_novo")

# Extract ESM-2 embeddings
embedder = ESMEmbedder(model_name="esm2_t33_650M_UR50D")
embedder.embed_library(library, embedding_key="esm2")

# Extract physicochemical features
calc = PhysicochemicalCalculator()
calc.calculate_for_library(library, embedding_key="physicochemical")

# Fuse embeddings
fusion = EmbeddingFusion(method="concatenate", embedding_names=["esm2", "physicochemical"])
fusion.fuse_library(library, embedding_key="fused")

# Save
library.to_json("library_with_embeddings.json", include_embeddings=True)
```

### Training a model

```python
from protophen.models.protophen import ProToPhenModel, ProToPhenConfig
from protophen.training.trainer import Trainer, TrainerConfig

# Configure model
model_config = ProToPhenConfig(
    protein_embedding_dim=1719,  # ESM-2 (1280) + physicochemical (439)
    cell_painting_dim=1500,
    predict_viability=True,
)

model = ProToPhenModel(model_config)

# Train
trainer = Trainer(model, train_loader, val_loader, TrainerConfig(epochs=100))
history = trainer.train()
```

### Active Learning
```python
from protophen.active_learning.selection import ExperimentSelector, SelectionConfig

selector = ExperimentSelector(
    model=trained_model,
    config=SelectionConfig(n_select=20, acquisition_method="hybrid"),
)

result = selector.select(candidate_loader, embeddings=candidate_embeddings)
print(f"Selected proteins: {result.selected_ids}")
```

### Command-Line Scripts
```bash
# Extract embeddings for a FASTA file
python scripts/extract_embeddings.py --input proteins.fasta --output embeddings/

# Train a model
python scripts/train_model.py --config configs/experiment.yaml

# Run active learning selection
python scripts/run_active_learning.py --model checkpoints/best.pt --candidates pool.json
```

### Serving
```bash
# Install serving dependencies
pip install 'protophen[serving]'

# Serve from a checkpoint
python scripts/serve.py --checkpoint checkpoints/best.pt

# Serve from the model registry
python scripts/serve.py --reigstry ./model_registry

# Serve with full configuration
python scripts/serve.py --checkpoint checkpoints/best.pt --config configs/deployment.yaml

# API available at http://localhost:8000
# Interactive docs at http://localhost:8000/docs
```

```bash
# Batch inference (FASTA or CSV input, Parquet or CSV output)
python scripts/batch_inference.py \
    --input proteins.fasta \
    --checkpoint checkpoints/best.pt \
    --output predictions.parquet \
    --uncertainty

# Docker deployment
docker build -t protophen:latest -f docker/Dockerfile .
docker run -p 8000:8000 -v ./checkpoints:/app/checkpoints:ro \
    protophen:latest python scripts/serve.py --checkpoint /app/checkpoints/best.pt
```

## Project Structure
```markdown
protophen/
├── __init__.py
├── data/
├── embeddings/
├── phenotype/
├── models/
├── training/
├── active_learning/
├── analysis/
├── serving/
└── utils/

scripts/                  # Top-level CLI scripts
├── serve.py
├── batch_inference.py
├── extract_embeddings.py
├── train_model.py
├── run_active_learning.py
├── download_jumpcp.py
├── curate_pretraining.py
├── pretrain_mapping.py
└── pretrain_phenotype.py

configs/                  # Configuration files
├── default.yaml
├── experiment.yaml
├── deployment.yaml
├── jumpcp.yaml
└── pretraining.yaml

docker/                   # Container definitions
├── Dockerfile
├── Dockerfile.gpu
└── docker-compose.yml
```
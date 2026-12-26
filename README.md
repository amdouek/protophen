# ProToPhen

**Project spec for predicting cellular responses to de novo-designed proteins.**

## Project status — 2026-12-26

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

### What it does not

Nobody has run Cell Painting on de novo designed proteins. Every number above
is an extrapolation from natural proteins — ToxSynFilter is the wrong organism,
Bits-to-Binders the wrong endpoint. **The output of this phase is a
specification for the experiment that would settle it**, which is the case for
generating that dataset rather than inferring around its absence.

### Open

- Structural binning via Foldseek — named in advance as the stronger method
  where sequence identity is absent; not yet run.
- Exploratory: does predicted phenotypic magnitude track ToxSynFilter toxicity?
  Expected to fail; cheap.
- Repo: strip the serving/registry/monitoring layer, fix the 722-vs-1500
  feature-dimension constant, the leaky split helpers, and three `torch.load`
  calls missing `weights_only`.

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
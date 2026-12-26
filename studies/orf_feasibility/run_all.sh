#!/usr/bin/env bash
# Reproduce the ORF feasibility study end to end.
#
# Prerequisites:
#   conda env create -f environment.yml && conda activate protophen
#   (or: mamba create -n protophen python=3.12 numpy pandas pyarrow scipy \
#        scikit-learn matplotlib seaborn requests tqdm pytorch mmseqs2 \
#        -c conda-forge -c bioconda && pip install transformers copairs pycytominer)
#
# Runtime on an M-series Mac (10 cores, 24 GB): ~1.5 h, dominated by ESM-2.
# Downloads ~0.4 GB from the Cell Painting Gallery and ~2.6 GB of model weights.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STUDY="$ROOT/studies/orf_feasibility"
RAW="$ROOT/data/raw/jump_orf"
RES="$STUDY/results"

PROFILE_URL="https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_all/workspace/profiles_assembled/ORF/v1.0a/profiles_wellpos_cc_var_mad_outlier_featselect_sphering_harmony.parquet"
ORF_META_URL="https://github.com/jump-cellpainting/datasets/raw/main/metadata/orf.csv.gz"

mkdir -p "$RAW" "$RES"

# ---------------------------------------------------------------- 0. download
if [[ ! -f "$RAW/orf_harmony.parquet" ]]; then
  echo ">> Downloading JUMP ORF Harmony profiles (~362 MB)"
  curl -fL --retry 3 -o "$RAW/orf_harmony.parquet" "$PROFILE_URL"
fi
if [[ ! -f "$RAW/orf.csv.gz" ]]; then
  echo ">> Downloading ORF construct metadata"
  curl -fL --retry 3 -o "$RAW/orf.csv.gz" "$ORF_META_URL"
fi

# ------------------------------------------------------------------ 1. build
echo ">> [1/12] Building dataset"
python "$STUDY/scripts/01_build_dataset.py" \
  --profiles "$RAW/orf_harmony.parquet" \
  --orf-meta "$RAW/orf.csv.gz" \
  --outdir "$RES/dataset"

# -------------------------------------------------------------- 2. sequences
echo ">> [2/12] Fetching protein sequences from NCBI (cached after first run)"
python "$STUDY/scripts/02_fetch_sequences.py" \
  --constructs "$RES/dataset/constructs.csv" \
  --outdir "$RES/dataset"

# ----------------------------------------------------------------- 3. splits
echo ">> [3/12] Building random and homology-disjoint splits"
python "$STUDY/scripts/03_make_splits.py" \
  --fasta "$RES/dataset/sequences.fasta" \
  --outdir "$RES/splits"

# --------------------------------------------------------- 4. representations
echo ">> [4/12] Computing representations (ESM-2 is the long pole)"
# HF_HUB_OFFLINE=1 after the first run: transformers will otherwise block
# indefinitely on a hub metadata check even when the weights are cached, which
# hangs hard behind a proxy. Unset it if you need to fetch the weights.
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
python "$STUDY/scripts/04_embed.py" \
  --sequences "$RES/dataset/sequences.csv" \
  --outdir "$RES/representations"

# --------------------------------------------------------------- 5. activity
echo ">> [5/12] Phenotypic activity gate"
# The `fast` backend computes the same average precision as copairs ~700x
# faster (copairs sorts all ~1.7e9 pairs; AP only needs the ranks of each
# well's handful of positives). Cross-check it whenever the data or the
# environment changes:
#   python "$STUDY/scripts/05_activity_gate.py" --wells ... --validate 5000
python "$STUDY/scripts/05_activity_gate.py" \
  --wells "$RES/dataset/wells_filtered.parquet" \
  --outdir "$RES/activity" || echo "   (activity gate failed; ungated results remain primary)"

# -------------------------------------------------------------- 6. benchmark
echo ">> [6/12] Running the benchmark (ungated; primary endpoint)"
python "$STUDY/scripts/06_benchmark.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --representations "$RES/representations" \
  --splits "$RES/splits/splits.csv" \
  --outdir "$RES/benchmark" \
  --gate all

# ----------------------------------------------------------------- 7. report
echo ">> [7/12] Figures and results table"
python "$STUDY/scripts/07_report.py" \
  --benchmark "$RES/benchmark" \
  --splits "$RES/splits/splits_log.json" \
  --dataset "$RES/dataset/filter_log.json" \
  --activity "$RES/activity/activity_log.json" \
  --outdir "$RES/report"

# =============================================================================
# Follow-up arms, pre-specified in DEVIATIONS.md Addendum A.
# Stages 8-9 need ~31 GB of free disk and roughly three hours on an M-series
# laptop. Stages 10-12 are cheap. None of them changes the primary endpoint.
# =============================================================================

# ------------------------------------------------ 8. per-residue embeddings
echo ">> [8/12] Per-residue ESM-2 embeddings (~31 GB memmap, ~45 min)"
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
python "$STUDY/scripts/08_residue_embed.py" \
  --sequences "$RES/dataset/sequences.csv" \
  --outdir "$RES/residues"

# ------------------------------------------------------- 9. attention probe
echo ">> [9/12] Residue-level attention probe (A2; ~2 h)"
python "$STUDY/scripts/09_attention_probe.py" \
  --residues "$RES/residues" \
  --consensus "$RES/dataset/consensus.parquet" \
  --splits "$RES/splits/splits.csv" \
  --pooled "$RES/representations/esm2_mean.npz" \
  --outdir "$RES/probe" \
  --regimes homology random

# ----------------------------------------------------- 6b. gated benchmark
echo ">> [10/12] Gated benchmark (A1 sensitivity arm)"
python "$STUDY/scripts/06_benchmark.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --representations "$RES/representations" \
  --splits "$RES/splits/splits.csv" \
  --activity "$RES/activity/activity.csv" \
  --outdir "$RES/benchmark_gated" \
  --gate both

# ------------------------------------------------- 10/11. class annotations
echo ">> [11/12] GO annotation and class analysis (A3)"
python "$STUDY/scripts/10_annotate.py" \
  --constructs "$RES/dataset/constructs.csv" \
  --outdir "$RES/annotation"

python "$STUDY/scripts/11_class_analysis.py" \
  --ranks "$RES/benchmark_gated/per_construct_ranks.csv.gz" \
  --annotations "$RES/annotation/annotations.csv" \
  --sequences "$RES/dataset/sequences.csv" \
  --consensus "$RES/dataset/consensus.parquet" \
  --outdir "$RES/classes"

# ------------------------------------------------------ 12. follow-up report
echo ">> [12/12] Follow-up figures and report"
python "$STUDY/scripts/12_report_followups.py" --results "$RES"

echo
echo "Done."
echo "  primary    : $RES/report/RESULTS.md"
echo "  follow-ups : $RES/report/FOLLOWUPS.md"
echo "  deviations : $STUDY/DEVIATIONS.md"

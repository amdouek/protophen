#!/usr/bin/env bash
# Reproduce the ORF feasibility study end to end.
#
# Usage:
#   ./run_all.sh                    # everything except the structural arm
#   ./run_all.sh --all              # everything, structural arm included
#   ./run_all.sh stratify           # one or more phases by name
#   ./run_all.sh --list             # show the phases and exit
#
# Phases, in dependency order:
#   core       stages 1-7    the primary study and its endpoint
#   followups  stages 8-12   Addendum A: residue probe, gating, class analysis
#   denovo     stages 13-18  Addendum C: de novo transfer estimate
#   structure  stages 19-25  Addendum E: structural binning   [NOT default]
#   stratify   stages 26-33  Addendum F: feature stratification, correction
#                            ladder, shrinkage, toxicity cross-check
#
# `structure` is excluded by default. It needs ~10 GB of model weights, the
# foldseek and mmseqs2 binaries, several hours of compute, and it downloads
# thousands of structures from EBI. Everything else runs from the two JUMP
# profiles and ESM-2. None of the later phases depends on it.
#
# Every stage is skipped when its output already exists, so a failed or
# interrupted run can simply be re-invoked.
#
# Prerequisites:
#   conda env create -f environment.yml && conda activate protophen
#   (or: mamba create -n protophen python=3.12 numpy pandas pyarrow scipy \
#        scikit-learn matplotlib seaborn requests tqdm pytorch mmseqs2 \
#        foldseek -c conda-forge -c bioconda && pip install transformers \
#        copairs pycytominer)
#
# Two inputs are not fetched automatically because they are not published as
# stable URLs. Both are only needed by `denovo` and later:
#   data/raw/denovo/toxsyn_7k_counts.csv   from github.com/wilkelab/ToxSynFilter
#   data/raw/denovo/toxsyn_7k_deseq.csv    from the same repository
#   data/raw/denovo/b2b_12k_results.csv    from github.com/kosonocky/bits-to-binders
# If they are absent the `denovo` phase reuses results/denovo/denovo_cohorts.csv
# when that exists, and otherwise stops with an explanatory message.
#
# Runtime on an M-series Mac (10 cores, 24 GB):
#   core ~1.5 h, followups ~3 h, denovo ~25 min, stratify ~25 min,
#   structure ~6 h plus downloads. Peak disk ~45 GB with every phase.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STUDY="$ROOT/studies/orf_feasibility"
RAW="$ROOT/data/raw/jump_orf"
RAW_STAGES="$ROOT/data/raw/jump_orf_stages"
RAW_DENOVO="$ROOT/data/raw/denovo"
RES="$STUDY/results"
S="$RES/structures"
SC="$STUDY/scripts"

GALLERY="https://cellpainting-gallery.s3.amazonaws.com/cpg0016-jump/source_all/workspace/profiles_assembled/ORF/v1.0a"
PROFILE_URL="$GALLERY/profiles_wellpos_cc_var_mad_outlier_featselect_sphering_harmony.parquet"
FEATSELECT_URL="$GALLERY/profiles_wellpos_cc_var_mad_outlier_featselect.parquet"
SPHERING_URL="$GALLERY/profiles_wellpos_cc_var_mad_outlier_featselect_sphering.parquet"
ORF_META_URL="https://github.com/jump-cellpainting/datasets/raw/main/metadata/orf.csv.gz"
HF="https://huggingface.co/facebook/esmfold_v1/resolve/main"

# A generic agent string: this study sends no identifying information to any
# of the services it queries.
UA="protophen-orf-feasibility/1.0"

ALL_PHASES=(core followups denovo structure stratify)
DEFAULT_PHASES=(core followups denovo stratify)

# ---------------------------------------------------------------- helpers
step()  { echo; echo ">> [$1] $2"; }
have()  { [[ -e "$1" ]]; }
fetch() {  # fetch <url> <dest> <description>
  have "$2" && return 0
  echo "   downloading $3"
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 -A "$UA" -o "$2" "$1"
}
want() { local p; for p in "${PHASES[@]}"; do [[ "$p" == "$1" ]] && return 0; done; return 1; }

PHASES=()
case "${1:-}" in
  --list) printf '%s\n' "${ALL_PHASES[@]}"; exit 0 ;;
  --all)  PHASES=("${ALL_PHASES[@]}") ;;
  "")     PHASES=("${DEFAULT_PHASES[@]}") ;;
  *)      PHASES=("$@") ;;
esac
for p in "${PHASES[@]}"; do
  printf '%s\n' "${ALL_PHASES[@]}" | grep -qx "$p" || { echo "unknown phase: $p" >&2; exit 2; }
done
echo "phases: ${PHASES[*]}"

mkdir -p "$RAW" "$RES"

# =============================================================================
# core -- stages 1-7. The primary study.
# =============================================================================
if want core; then

fetch "$PROFILE_URL"  "$RAW/orf_harmony.parquet" "JUMP ORF Harmony profiles (~362 MB)"
fetch "$ORF_META_URL" "$RAW/orf.csv.gz"          "ORF construct metadata"

step 1 "Building dataset"
have "$RES/dataset/consensus.parquet" || python "$SC/01_build_dataset.py" \
  --profiles "$RAW/orf_harmony.parquet" --orf-meta "$RAW/orf.csv.gz" \
  --outdir "$RES/dataset"

step 2 "Fetching protein sequences from NCBI (cached after first run)"
have "$RES/dataset/sequences.fasta" || python "$SC/02_fetch_sequences.py" \
  --constructs "$RES/dataset/constructs.csv" --outdir "$RES/dataset"

step 3 "Building random and homology-disjoint splits"
have "$RES/splits/splits.csv" || python "$SC/03_make_splits.py" \
  --fasta "$RES/dataset/sequences.fasta" --outdir "$RES/splits"

step 4 "Computing representations (ESM-2 is the long pole)"
# HF_HUB_OFFLINE=1 after the first run: transformers will otherwise block
# indefinitely on a hub metadata check even when the weights are cached, which
# hangs hard behind a proxy. Unset it if you need to fetch the weights.
have "$RES/representations/esm2_meanvar.npz" || \
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
python "$SC/04_embed.py" --sequences "$RES/dataset/sequences.csv" \
  --outdir "$RES/representations"

step 5 "Phenotypic activity gate"
# The `fast` backend computes the same average precision as copairs ~700x
# faster (copairs sorts all ~1.7e9 pairs; AP only needs the ranks of each
# well's handful of positives). Cross-check it whenever the data or the
# environment changes:
#   python "$SC/05_activity_gate.py" --wells ... --validate 5000
have "$RES/activity/activity.csv" || python "$SC/05_activity_gate.py" \
  --wells "$RES/dataset/wells_filtered.parquet" --outdir "$RES/activity" \
  || echo "   (activity gate failed; ungated results remain primary)"

step 6 "Running the benchmark (ungated; primary endpoint)"
have "$RES/benchmark/summary.csv" || python "$SC/06_benchmark.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --representations "$RES/representations" \
  --splits "$RES/splits/splits.csv" --outdir "$RES/benchmark" --gate all

step 7 "Figures and results table"
python "$SC/07_report.py" --benchmark "$RES/benchmark" \
  --splits "$RES/splits/splits_log.json" \
  --dataset "$RES/dataset/filter_log.json" \
  --activity "$RES/activity/activity_log.json" --outdir "$RES/report"

fi

# =============================================================================
# followups -- stages 8-12. Pre-specified in DEVIATIONS.md Addendum A.
# Stages 8-9 need ~31 GB of free disk and roughly three hours. None of them
# changes the primary endpoint.
# =============================================================================
if want followups; then

step 8 "Per-residue ESM-2 embeddings (~31 GB memmap, ~45 min)"
have "$RES/residues/index.csv" || \
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
python "$SC/08_residue_embed.py" --sequences "$RES/dataset/sequences.csv" \
  --outdir "$RES/residues"

step 9 "Residue-level attention probe (A2; ~2 h)"
have "$RES/probe/results.csv" || python "$SC/09_attention_probe.py" \
  --residues "$RES/residues" --consensus "$RES/dataset/consensus.parquet" \
  --splits "$RES/splits/splits.csv" \
  --pooled "$RES/representations/esm2_mean.npz" \
  --outdir "$RES/probe" --regimes homology random

step 10 "Gated benchmark (A1 sensitivity arm)"
have "$RES/benchmark_gated/summary.csv" || python "$SC/06_benchmark.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --representations "$RES/representations" \
  --splits "$RES/splits/splits.csv" --activity "$RES/activity/activity.csv" \
  --outdir "$RES/benchmark_gated" --gate both

step 11 "GO annotation and class analysis (A3)"
have "$RES/annotation/annotations.csv" || python "$SC/10_annotate.py" \
  --constructs "$RES/dataset/constructs.csv" --outdir "$RES/annotation"
have "$RES/classes/class_results.csv" || python "$SC/11_class_analysis.py" \
  --ranks "$RES/benchmark_gated/per_construct_ranks.csv.gz" \
  --annotations "$RES/annotation/annotations.csv" \
  --sequences "$RES/dataset/sequences.csv" \
  --consensus "$RES/dataset/consensus.parquet" --outdir "$RES/classes"

step 12 "Follow-up figures and report"
python "$SC/12_report_followups.py" --results "$RES"

fi

# =============================================================================
# denovo -- stages 13-18. Addendum C: can anything be said about de novo
# designs from a model fitted to natural proteins?
# =============================================================================
if want denovo; then

step 13 "Generalisation: leave-one-class-out and distance-to-training (C)"
have "$RES/generalisation/loco_results.csv" || python "$SC/13_generalisation.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --splits "$RES/splits/splits.csv" \
  --representations "$RES/representations" \
  --annotations "$RES/annotation/annotations.csv" \
  --outdir "$RES/generalisation"

step 14 "Assembling the published de novo cohorts"
if have "$RES/denovo/denovo_cohorts.csv"; then
  echo "   already assembled; skipping"
elif have "$RAW_DENOVO/b2b_12k_results.csv"; then
  python "$SC/14_denovo_cohorts.py" --raw "$RAW_DENOVO" --outdir "$RES/denovo"
else
  echo "   ERROR: de novo cohort CSVs not found under $RAW_DENOVO" >&2
  echo "   See the prerequisites at the top of this script." >&2
  exit 1
fi

step 15 "Embedding the de novo designs"
have "$RES/denovo/representations/esm2_meanvar.npz" || \
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TOKENIZERS_PARALLELISM=false \
python "$SC/04_embed.py" --sequences "$RES/denovo/denovo_sequences.csv" \
  --outdir "$RES/denovo/representations"

step 16 "Functional binning by sequence k-NN (C1)"
have "$RES/binning/binning_validation.csv" || python "$SC/15_binning.py" \
  --representations "$RES/representations" \
  --annotations "$RES/annotation/annotations.csv" \
  --splits "$RES/splits/splits.csv" \
  --denovo "$RES/denovo/representations" --outdir "$RES/binning"

step 17 "Competence estimators (C2)"
have "$RES/competence/competence_benchmark.csv" || python "$SC/16_competence.py" \
  --generalisation "$RES/generalisation" \
  --representations "$RES/representations" \
  --annotations "$RES/annotation/annotations.csv" \
  --sequences "$RES/dataset/sequences.csv" \
  --splits "$RES/splits/splits.csv" --outdir "$RES/competence"

step 18 "De novo estimate and report (C3)"
python "$SC/17_denovo_estimate.py" --results "$RES"
python "$SC/18_report_denovo.py" --results "$RES"

fi

# =============================================================================
# structure -- stages 19-25. Addendum E. Off by default: ~10 GB of weights,
# foldseek and mmseqs2 binaries, several hours, and thousands of EBI requests.
# =============================================================================
if want structure; then

command -v foldseek >/dev/null || { echo "foldseek not on PATH" >&2; exit 1; }
command -v mmseqs   >/dev/null || { echo "mmseqs not on PATH" >&2; exit 1; }

step 19 "Fetching ESMFold weights (~7.9 GB; no safetensors upstream)"
for f in config.json special_tokens_map.json tokenizer_config.json vocab.txt; do
  fetch "$HF/$f" "$S/esmfold_model/$f" "esmfold_v1/$f"
done
fetch "$HF/pytorch_model.bin" "$S/esmfold_model/pytorch_model.bin" \
  "esmfold_v1/pytorch_model.bin (7.9 GB)"

step 20 "Folding the de novo cohorts (resumable; several hours)"
# float32, not fp16 -- see E1-note (f). The script exits on a time budget and
# resumes from pdb/, so loop until it stops making progress.
prev=-1
while :; do
  n=$(ls "$S/denovo_fold/pdb" 2>/dev/null | wc -l | tr -d ' ')
  [[ "$n" == "$prev" ]] && break
  prev="$n"
  python "$SC/19_fold_denovo.py" "$S/esmfold_model" \
    "$RES/denovo/denovo_cohorts.csv" "$S/denovo_fold" \
    --max-seconds 1800 --n-b2b 1000 --seed 1
done

step 21 "Mapping ORF constructs to UniProt accessions"
have "$S/uniprot_map.csv" || python "$SC/20_map_uniprot.py" \
  "$RES/dataset/constructs.csv" "$S/uniprot_map.csv"

step 22 "Fetching AlphaFold DB structures (resumable)"
prev=-1
while :; do
  n=$(ls "$S/afdb_pdb" 2>/dev/null | wc -l | tr -d ' ')
  [[ "$n" == "$prev" ]] && break
  prev="$n"
  python "$SC/21_fetch_afdb.py" "$S/uniprot_map_subset.csv" "$S/afdb_pdb" \
    --max-seconds 1800
done

step 23 "Building the structural comparison inputs"
have "$S/fasta/struct_subset.csv" || python "$SC/22_build_struct_inputs.py" \
  "$STUDY" "$S/fasta"

step 24 "ProstT5 3Di databases (2.3 GB of weights on first run)"
FSTMP="${TMPDIR:-/tmp}/protophen_foldseek"
mkdir -p "$FSTMP"
have "$S/prostt5/weights" || foldseek databases ProstT5 "$S/prostt5/weights" "$FSTMP"
have "$S/prostt5/orfDB" || foldseek createdb "$S/fasta/orf_subset.fasta" \
  "$S/prostt5/orfDB" --prostt5-model "$S/prostt5/weights"
have "$S/prostt5/denovoDB" || foldseek createdb "$S/fasta/denovo_subset.fasta" \
  "$S/prostt5/denovoDB" --prostt5-model "$S/prostt5/weights"

step 25 "Structural binning head-to-head (E1)"
have "$RES/structural_binning/binning_validation_struct.csv" || \
python "$SC/23_structural_binning.py" "$STUDY" --tmp "$FSTMP"

step 26 "AlphaFold cross-check (real coordinates vs predicted 3Di)"
have "$RES/structural_binning/afdb_crosscheck.csv" || \
python "$SC/24_afdb_crosscheck.py" "$STUDY" --tmp "${TMPDIR:-/tmp}/protophen_afdb"

step 27 "Structural figures and report"
python "$SC/25_report_structure.py" "$STUDY"

fi

# =============================================================================
# stratify -- stages 26-33. Addendum F: which morphology is predictable, does
# correction matter, does shrinkage help, does magnitude track toxicity.
# =============================================================================
if want stratify; then

fetch "$FEATSELECT_URL" "$RAW_STAGES/featselect.parquet" \
  "JUMP ORF uncorrected profile (~345 MB)"
fetch "$SPHERING_URL"   "$RAW_STAGES/sphering.parquet" \
  "JUMP ORF whitened profile (~345 MB)"

step 28 "Building the upstream correction-stage consensus profiles"
have "$RES/stages/consensus_featselect.parquet" || \
python "$SC/26_build_stage_profiles.py" \
  --featselect "$RAW_STAGES/featselect.parquet" \
  --sphering "$RAW_STAGES/sphering.parquet" \
  --wells "$RES/dataset/wells_filtered.parquet" --outdir "$RES/stages"

step 29 "Feature-family stratification against size-matched nulls (F1; ~10 min)"
have "$RES/stratify/family_results.csv" || python "$SC/27_feature_stratify.py" \
  --consensus "$RES/stages/consensus_featselect.parquet" \
  --feature-map "$RES/stages/feature_map.csv" \
  --well-map "$RES/stages/well_plate_map.csv" \
  --splits "$RES/splits/splits.csv" \
  --representation "$RES/representations/esm2_meanvar.npz" \
  --outdir "$RES/stratify" --arms z raw resid_z --n-null 50

step 30 "Correction ladder, with the batch-residualised arm (F2)"
have "$RES/ladder/ladder_results.csv" || python "$SC/28_correction_ladder.py" \
  --stage featselect="$RES/stages/consensus_featselect.parquet" \
  --stage sphering="$RES/stages/consensus_sphering.parquet" \
  --stage harmony="$RES/dataset/consensus.parquet" \
  --well-map "$RES/stages/well_plate_map.csv" \
  --splits "$RES/splits/splits.csv" \
  --representation "$RES/representations/esm2_meanvar.npz" \
  --outdir "$RES/ladder"

step 31 "Per-construct noise weighting (F3)"
have "$RES/shrinkage/shrinkage_results.csv" || python "$SC/29_shrinkage.py" \
  --wells "$RES/dataset/wells_filtered.parquet" \
  --splits "$RES/splits/splits.csv" \
  --representation "$RES/representations/esm2_meanvar.npz" \
  --outdir "$RES/shrinkage"

step 32 "Toxicity cross-check, and its interrogation (F4)"
python "$SC/30_toxicity_crosscheck.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --orf-rep "$RES/representations/esm2_meanvar.npz" \
  --denovo-rep "$RES/denovo/representations/esm2_meanvar.npz" \
  --cohorts "$RES/denovo/denovo_cohorts.csv" \
  --competence "$RES/denovo/denovo_competence.csv" --outdir "$RES/toxicity"
# The interrogation is not optional. F4 pre-committed that a positive result
# would be explained before it was believed, and this is that explanation.
python "$SC/31_toxicity_interrogate.py" \
  --consensus "$RES/dataset/consensus.parquet" \
  --orf-reps "$RES/representations" \
  --denovo-reps "$RES/denovo/representations" \
  --cohorts "$RES/denovo/denovo_cohorts.csv" --outdir "$RES/toxicity"

step 33 "Confound and dimensionality record"
python "$SC/33_confound_dimension.py" \
  --well-map "$RES/stages/well_plate_map.csv" \
  --splits "$RES/splits/splits.csv" \
  --stage featselect="$RES/stages/consensus_featselect.parquet" \
  --stage sphering="$RES/stages/consensus_sphering.parquet" \
  --stage harmony="$RES/dataset/consensus.parquet" --outdir "$RES/stages"

step 34 "Stratification figure and report"
python "$SC/32_report_stratify.py" --stratify "$RES/stratify" \
  --ladder "$RES/ladder" --shrinkage "$RES/shrinkage" \
  --toxicity "$RES/toxicity" --stages "$RES/stages" --outdir "$RES/report"

fi

echo
echo "Done. Phases run: ${PHASES[*]}"
echo "  primary     : $RES/report/RESULTS.md"
echo "  follow-ups  : $RES/report/FOLLOWUPS.md"
if want denovo;    then echo "  de novo     : $RES/report/DENOVO.md"; fi
if want structure; then echo "  structure   : $RES/report/STRUCTURE.md"; fi
if want stratify;  then echo "  stratify    : $RES/report/STRATIFY.md"; fi
echo "  deviations  : $STUDY/DEVIATIONS.md"

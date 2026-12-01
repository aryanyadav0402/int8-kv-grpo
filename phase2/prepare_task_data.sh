#!/usr/bin/env bash
#SBATCH --job-name=mismatch-task-data
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/task-data-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
test "$(hostname -s)" = "<node>"
test -x "$PY"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" PYTHONNOUSERSITE=1 PYTHONPATH="$SCRATCH/verl"
mkdir -p "$SCRATCH/tmp" "$SCRATCH/hf"

"$PY" "$BASE/code/canonicalize_gsm8k.py" \
  --source-dir "$SCRATCH/data/gsm8k_strict" \
  --destination-dir "$BASE/data/gsm8k_strict/v1"

MATH_DIR="$BASE/data/math_lighteval/v1"
if [[ ! -f "$MATH_DIR/train.parquet" || ! -f "$MATH_DIR/test.parquet" ]]; then
  "$PY" "$SCRATCH/verl/examples/data_preprocess/math_dataset.py" \
    --local_save_dir "$MATH_DIR"
fi
"$PY" "$BASE/code/write_dataset_manifest.py" \
  --directory "$MATH_DIR" --dataset DigitalLearningGmbH/MATH-lighteval \
  --prompt-note 'Pinned verl math_dataset.py asks for a final answer within \\boxed{} in both splits.'

SAIL_DIR="$BASE/data/sail_math_1460/v1"
mkdir -p "$SAIL_DIR"
if [[ ! -s "$SAIL_DIR/train.parquet" ]]; then
  curl -fL --retry 3 \
    'https://raw.githubusercontent.com/sail-sg/Precision-RL-verl/a4a7659dfababdc94c74c76c3c0155e561d71748/sanity_test/math_1460.parquet' \
    -o "$SAIL_DIR/train.parquet"
fi
if [[ ! -s "$SAIL_DIR/test.parquet" ]]; then
  cp "$SAIL_DIR/train.parquet" "$SAIL_DIR/test.parquet"
fi
"$PY" "$BASE/code/write_dataset_manifest.py" \
  --directory "$SAIL_DIR" --dataset sail-sg/Precision-RL-verl/sanity_test/math_1460 \
  --prompt-note 'Train and validation both use the original 1460-row sail sanity parquet; the one-step gate does not alter baseline weights.'

"$PY" "$BASE/code/prepare_sail_scored.py" \
  --source "$SAIL_DIR/train.parquet" \
  --destination-dir "$BASE/data/sail_math_1460/v2"

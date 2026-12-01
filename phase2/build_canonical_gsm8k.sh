#!/usr/bin/env bash
#SBATCH --job-name=canonical-gsm8k
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/USER/mismatch-lab/results/canonical-gsm8k-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
test "$(hostname -s)" = "<node>"
PY="$SCRATCH/verl/.venv/bin/python"
test -x "$PY"
"$PY" "$BASE/code/canonicalize_gsm8k.py" \
  --source-dir "$SCRATCH/data/gsm8k_strict" \
  --destination-dir "$BASE/data/gsm8k_strict/v1"

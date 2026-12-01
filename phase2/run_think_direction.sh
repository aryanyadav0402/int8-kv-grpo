#!/usr/bin/env bash
#SBATCH --job-name=tk49-think-direction
#SBATCH --no-requeue
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/tk49-think-direction-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
SCRIPT="$BASE/code/think_direction.py"
RUN="$BASE/results/tk49-think-direction-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$SCRIPT"
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf"
sha256sum "$0" > "$RUN/wrapper_sha256.txt"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$SCRATCH/verl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sha256sum "$SCRIPT" > "$RUN/script_sha256.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
"$PY" "$SCRIPT" --out "$RUN" > "$RUN/run.log" 2>&1

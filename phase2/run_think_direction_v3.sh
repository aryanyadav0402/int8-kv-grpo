#!/usr/bin/env bash
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --nice=100
#SBATCH --job-name=tk56-alpha
#SBATCH --output=/home/USER/mismatch-lab/results/tk56-alpha-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
RUN="$BASE/results/tk56-alpha-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -f "$RUN/submission_manifest.json"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$SCRATCH/verl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
sha256sum "$0" "$BASE/code/tk56/think_direction_v3.py" "$BASE/code/tk51-alpha/think_direction_c.py" "$BASE/code/think_direction.py" > "$RUN/scripts_sha256.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit_code.txt"; date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
"$PY" "$BASE/code/tk56/think_direction_v3.py" --out "$RUN" > "$RUN/run.log" 2>&1

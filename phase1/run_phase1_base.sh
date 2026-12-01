#!/usr/bin/env bash
#SBATCH --job-name=mismatch-p1-base
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/phase1-base-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
RUN="$BASE/results/phase1/base-${SLURM_JOB_ID:?}"
DATASET="$BASE/data/gsm8k_strict/v2/dataset_manifest.json"
test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$DATASET"
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONPATH="$BASE/code:$VERL"
export VERL_ROOT="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"

"$PY" "$BASE/phase1/gen_vllm.py" \
  --model Qwen/Qwen3-1.7B --dataset_manifest "$DATASET" \
  --chat_template_kwargs '{"enable_thinking":false}' \
  --max_model_len 1536 --out "$RUN/generation" \
  > "$RUN/generation.log" 2>&1

"$PY" "$BASE/phase1/recompute_trainer.py" \
  --model Qwen/Qwen3-1.7B \
  --in "$RUN/generation/rollouts.parquet" \
  --out "$RUN/scored" \
  > "$RUN/recompute.log" 2>&1

PYTHONPATH="$SCRATCH/analysis-extras:$PYTHONPATH" "$PY" "$BASE/phase1/analyze_phase1.py" \
  --in "$RUN/scored/scored.parquet" \
  --out "$RUN/analysis" \
  > "$RUN/analysis.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

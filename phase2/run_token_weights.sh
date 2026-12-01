#!/usr/bin/env bash
#SBATCH --job-name=tk53-token-weights
#SBATCH --no-requeue
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/tk53-token-weights-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
SCRIPT="$BASE/code/tk53/token_weights.py"
TOKENIZER="$SCRATCH/hf/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
RUN="$BASE/results/tk53-token-weights-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$SCRIPT"
[[ ! -e "$RUN" && ! -L "$RUN" ]] || { echo "run folder already exists: $RUN" >&2; exit 1; }
mkdir "$RUN"
sha256sum "$0" > "$RUN/wrapper_sha256.txt"
sha256sum "$SCRIPT" > "$RUN/script_sha256.txt"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$SCRATCH/verl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit_code.txt"; date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
"$PY" "$SCRIPT" --tokenizer "$TOKENIZER" --out "$RUN/token_weights.json" \
  --probe "untrained_int8=$BASE/results/phase1/p1h-sail-int8kv-3673897" \
  --probe "untrained_bf16=$BASE/results/phase1/p1h-sail-bf16-triton-3673893" \
  --probe "A1=$BASE/results/phase1/p1t-a1-int8kv-3677673" \
  --probe "A2=$BASE/results/phase1/p1t-a2-int8kv-3677492" \
  --probe "A3=$BASE/results/phase1/p1t-a3-int8kv-3677675" \
  --probe "B1=$BASE/results/phase1/p1t-b1-int8kv-3677491" \
  --probe "B2=$BASE/results/phase1/p1t-b2-int8kv-3677677" \
  --probe "B3=$BASE/results/phase1/p1t-b3-int8kv-3677679" \
  --probe "C1=$BASE/results/phase1/p1t-c1-int8kv-3688066" \
  --probe "C2=$BASE/results/phase1/p1t-c2-int8kv-3688084" \
  --probe "C3=$BASE/results/phase1/p1t-c3-int8kv-3688102"

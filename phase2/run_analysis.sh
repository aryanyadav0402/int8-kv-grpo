#!/usr/bin/env bash
#SBATCH --job-name=mismatch-analysis
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/USER/mismatch-lab/results/analysis-%j.out
set -x
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
RUN_NAME="${RUN_NAME:?}"
RUN_JOB_ID="${RUN_JOB_ID:?}"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "invalid RUN_NAME: $RUN_NAME" >&2; exit 1; }
[[ "$RUN_JOB_ID" =~ ^[0-9]+$ ]] || { echo "invalid RUN_JOB_ID: $RUN_JOB_ID" >&2; exit 1; }
RUN="$BASE/results/analysis-${RUN_NAME}-${SLURM_JOB_ID:?}"
ROLLOUT="$SCRATCH/rollouts/$RUN_NAME"
METRICS="$BASE/results/run-arm-${RUN_NAME}-${RUN_JOB_ID}/metrics-${RUN_JOB_ID}.jsonl"
test "$(hostname -s)" = "<node>"
test -x "$PY"; test -d "$ROLLOUT"; test -f "$METRICS"; test -f "$RUN/submission_manifest.json"
export PYTHONNOUSERSITE=1 PYTHONPATH="$SCRATCH/verl"
set +e
"$PY" "$BASE/code/paired_progress.py" --in "$ROLLOUT" --steps 44 --rows-per-step 512 --metrics "$METRICS" --out "$RUN/paired.json" > "$RUN/paired.log" 2>&1
paired=$?
"$PY" "$BASE/code/zero_advantage.py" --in "$ROLLOUT" --steps 44 --rows-per-step 512 --out "$RUN/zero_advantage.json" > "$RUN/zero_advantage.log" 2>&1
zero_advantage=$?
"$PY" "$BASE/code/dump_groups.py" --in "$ROLLOUT" --steps 44 --out "$RUN/groups.tsv" > "$RUN/dump_groups.log" 2>&1
dump_groups=$?
set -e
printf 'paired=%s\nzero_advantage=%s\ndump_groups=%s\n' "$paired" "$zero_advantage" "$dump_groups" > "$RUN/exit_codes.txt"
if [ "$paired" -ne 0 ] || [ "$zero_advantage" -ne 0 ] || [ "$dump_groups" -ne 0 ]; then exit 1; fi

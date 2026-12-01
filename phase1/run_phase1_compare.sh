#!/usr/bin/env bash
#SBATCH --job-name=mismatch-p1-compare
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/phase1-compare-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
OVERLAY="$SCRATCH/analysis-extras"
: "${COMPARE_ID:?}"
: "${SCORED_LIST:?}"
[[ "$COMPARE_ID" =~ ^[a-z0-9-]+$ ]] || { echo "invalid COMPARE_ID: $COMPARE_ID" >&2; exit 1; }
read -r -a SCORED <<< "$SCORED_LIST"
for scored in "${SCORED[@]}"; do
  [[ "$scored" = /* ]] || { echo "scored path must be absolute: $scored" >&2; exit 1; }
done
RUN="$BASE/results/phase1/compare-${COMPARE_ID}-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -x "$PY"
test -d "$OVERLAY"
for scored in "${SCORED[@]}"; do test -f "$scored"; done
mkdir -p "$RUN"
date -u +%FT%TZ > "$RUN/start_time.txt"
printf 'COMPARE_ID=%s\nSCORED_LIST=%s\n' "$COMPARE_ID" "$SCORED_LIST" > "$RUN/config_env.txt"
PYTHONPATH="$OVERLAY:$BASE/code:$VERL" "$PY" -c \
  'import matplotlib, numpy; matplotlib.use("Agg"); import matplotlib.pyplot; print(matplotlib.__version__, numpy.__version__, numpy.__file__)' \
  > "$RUN/import_check.txt" 2> "$RUN/import_check.err"
read -r MPL_VERSION NUMPY_VERSION NUMPY_FILE < "$RUN/import_check.txt"
[[ "$NUMPY_VERSION" = 2.4.6 && "$NUMPY_FILE" = "$VERL/.venv/"* ]]
test -z "$(find "$OVERLAY" -maxdepth 1 -iname 'numpy*' -print -quit)"
LABEL_ARGS=()
if [[ -n "${LABELS:-}" ]]; then LABEL_ARGS=(--labels "$LABELS"); fi
PYTHONPATH="$OVERLAY:$BASE/code:$VERL" "$PY" "$BASE/phase1/analyze_phase1.py" \
  --in "${SCORED[@]}" --out "$RUN/analysis" "${LABEL_ARGS[@]}" > "$RUN/analysis.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

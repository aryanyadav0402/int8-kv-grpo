#!/usr/bin/env bash
#SBATCH --job-name=mismatch-p1-analysis
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/phase1-analysis-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
OVERLAY="$SCRATCH/analysis-extras"
RUN="$BASE/results/phase1/analysis-only-${SLURM_JOB_ID:?}"
SCORED="$BASE/results/phase1/base-3663716/scored/scored.parquet"
OUT="$BASE/results/phase1/base-3663716/analysis"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$SCORED"
test ! -e "$OVERLAY"
mkdir -p "$RUN" "$OVERLAY"
date -u +%FT%TZ > "$RUN/start_time.txt"
ls "$VERL/.venv/lib/python3.12/site-packages" | sha256sum > "$RUN/venv_site_packages_before.sha256"
"$BASE/.bootstrap-venv/bin/uv" pip install --python "$PY" --target "$OVERLAY" --no-deps \
  matplotlib==3.11.2 contourpy cycler fonttools kiwisolver pyparsing > "$RUN/uv.log" 2>&1
ls "$VERL/.venv/lib/python3.12/site-packages" | sha256sum > "$RUN/venv_site_packages_after.sha256"
cmp "$RUN/venv_site_packages_before.sha256" "$RUN/venv_site_packages_after.sha256"
if ! PYTHONPATH="$OVERLAY" "$PY" -c \
  'import matplotlib, numpy; matplotlib.use("Agg"); import matplotlib.pyplot; print(matplotlib.__version__, numpy.__version__, numpy.__file__)' \
  > "$RUN/import_check.txt" 2> "$RUN/import_check.err"; then
  echo 'matplotlib/numpy import check failed; removing the overlay and stopping' > "$RUN/failure.txt"
  rm -rf -- "$OVERLAY"
  exit 1
fi
read -r MPL_VERSION NUMPY_VERSION NUMPY_FILE < "$RUN/import_check.txt"
if [[ "$NUMPY_VERSION" != 2.4.6 || "$NUMPY_FILE" != "$VERL/.venv/"* ]] || \
   find "$OVERLAY" -maxdepth 1 -iname 'numpy*' -print -quit | grep -q .; then
  echo 'numpy version/path or overlay check failed; removing the overlay and stopping' > "$RUN/failure.txt"
  rm -rf -- "$OVERLAY"
  exit 1
fi
printf '%s\n' "$MPL_VERSION" > "$RUN/matplotlib_version.txt"
PYTHONPATH="$OVERLAY:$BASE/code:$VERL" "$PY" "$BASE/phase1/analyze_phase1.py" \
  --in "$SCORED" --out "$OUT" > "$RUN/analysis.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

#!/usr/bin/env bash
#SBATCH --job-name=mismatch-verl-provenance
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/USER/mismatch-lab/results/tk20-provenance-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
RUN="$BASE/results/tk20-provenance-${SLURM_JOB_ID:?}"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$BASE/code/tree_hash.py"
test -f "$RUN/submission_manifest.json"
date -u +%FT%TZ > "$RUN/start_time.txt"
export PYTHONPATH="$VERL" PYTHONNOUSERSITE=1
"$PY" "$BASE/code/tree_hash.py" "$VERL/verl" > "$RUN/scratch_tree.txt"
"$PY" "$BASE/code/tree_hash.py" "$BASE/verl/verl" > "$RUN/shared_tree.txt"
"$PY" -c 'import verl; print(verl.__file__)' > "$RUN/verl_import.txt"

"$PY" - "$BASE/code" "$VERL/verl" "$BASE/verl/verl" "$RUN" "$VERL" <<'PY'
import sys
from pathlib import Path

code, scratch, shared, run, verl = map(Path, sys.argv[1:])
sys.path.insert(0, str(code))
from tree_hash import entries

scratch_hash = (run / "scratch_tree.txt").read_text().strip()
shared_hash = (run / "shared_tree.txt").read_text().strip()
import_path = Path((run / "verl_import.txt").read_text().strip()).resolve()
expected = (verl / "verl").resolve()
if scratch_hash != shared_hash:
    left, right = dict(entries(scratch)), dict(entries(shared))
    differences = [name for name in sorted(left.keys() | right.keys())
                   if left.get(name) != right.get(name)]
    (run / "differing_files.txt").write_text("\n".join(differences) + "\n")
    (run / "failure.txt").write_text("runtime and shared verl package trees differ\n")
    raise SystemExit(1)
if not import_path.is_relative_to(expected):
    (run / "failure.txt").write_text(f"verl import is outside scratch: {import_path}\n")
    raise SystemExit(1)
print(f"hashes match: {scratch_hash}; verl import: {import_path}")
PY
date -u +%FT%TZ > "$RUN/end_time.txt"

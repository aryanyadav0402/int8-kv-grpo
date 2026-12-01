#!/usr/bin/env bash
#SBATCH --job-name=mismatch-merge
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=none
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/home/USER/mismatch-lab/results/merge-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
SRC_ACTOR_DIR="${SRC_ACTOR_DIR:?}"
TARGET_DIR="${TARGET_DIR:?}"
[[ -d "$SRC_ACTOR_DIR" && -f "$SRC_ACTOR_DIR/fsdp_config.json" ]] || { echo "source must be a folder with fsdp_config.json: $SRC_ACTOR_DIR" >&2; exit 1; }
[[ "$TARGET_DIR" = "$SCRATCH/models/"* && "$TARGET_DIR" != "$SCRATCH/models/" && "$TARGET_DIR" != *"/../"* && "$TARGET_DIR" != */.. ]] || { echo "invalid TARGET_DIR: $TARGET_DIR" >&2; exit 1; }
[[ ! -e "$TARGET_DIR" && ! -L "$TARGET_DIR" ]] || { echo "target already exists: $TARGET_DIR" >&2; exit 1; }
test "$(hostname -s)" = "<node>"
test -x "$PY"
"$PY" - "$SCRATCH/models" "$SRC_ACTOR_DIR" "$TARGET_DIR" <<'PYGUARD'
import sys
from pathlib import Path

root, source, target = (Path(p).resolve() for p in sys.argv[1:])
if target == root or root not in target.parents:
    print(f"invalid TARGET_DIR: {sys.argv[3]}", file=sys.stderr)
    sys.exit(1)
if target == source or source in target.parents:
    print(f"target is inside source: {sys.argv[3]}", file=sys.stderr)
    sys.exit(1)
PYGUARD
RUN="$BASE/results/merge-${SLURM_JOB_ID:?}"
test -f "$RUN/submission_manifest.json" || { echo "missing submission manifest: $RUN/submission_manifest.json" >&2; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" TOKENIZERS_PARALLELISM=false
mkdir -p "$SCRATCH/tmp" "$SCRATCH/hf" "$SCRATCH/cache"
"$PY" -m verl.model_merger merge --backend fsdp --local_dir "$SRC_ACTOR_DIR" --target_dir "$TARGET_DIR" > "$RUN/merge.log" 2>&1
"$PY" - "$TARGET_DIR" <<'PYWEIGHTS' > "$RUN/weight_sha256.json"
import hashlib
import json
import sys
from pathlib import Path

target = Path(sys.argv[1])
weights = sorted(p for p in target.glob("*.safetensors") if p.is_file())
if not weights:
    print(f"no weight files in target: {target}", file=sys.stderr)
    sys.exit(1)
hashes = {}
for path in weights:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    hashes[path.name] = digest.hexdigest()
print(json.dumps(hashes, indent=2, sort_keys=True))
PYWEIGHTS
ls -l "$TARGET_DIR" > "$RUN/files.txt"
du -sh "$TARGET_DIR" > "$RUN/size.txt"

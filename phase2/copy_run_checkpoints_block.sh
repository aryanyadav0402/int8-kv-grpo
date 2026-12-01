#!/usr/bin/env bash
#SBATCH --job-name=tk56-copy
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=none
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/USER/mismatch-lab/results/tk56-copy-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
ARM="${ARM:?}"
SEED="${SEED:?}"
RUN_TAG="${RUN_TAG:?}"
COPY_STEPS="${COPY_STEPS:-22 44}"
PROJECT_GIT_SHA="${PROJECT_GIT_SHA:?}"
[[ "$PROJECT_GIT_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$ARM" =~ ^(S0C0|S0T0|S2C0|S2C1)$ && "$SEED" =~ ^[0-9]+$ && "$RUN_TAG" =~ ^[A-Za-z0-9_-]+$ ]]
[[ "$COPY_STEPS" = '22 44' || "$COPY_STEPS" = 1 ]]
test "$(hostname -s)" = "<node>"
RUN="$BASE/results/tk56-copy-${SLURM_JOB_ID:?}-${ARM}-s${SEED}"
[[ ! -e "$RUN" && ! -L "$RUN" ]]
# Check ALL sources and destinations before making any output or copy.
for step in $COPY_STEPS; do
  SRC="$SCRATCH/ckpt/${ARM}-s${SEED}-b8192-${RUN_TAG}/global_step_${step}/actor/huggingface"
  TARGET="$BASE/models/v3-${ARM}-s${SEED}-step${step}"
  test -f "$SRC/model.safetensors"
  [[ ! -e "$TARGET" && ! -L "$TARGET" && ! -e "$TARGET.sha256" && ! -L "$TARGET.sha256" ]] || {
    echo "copy destination already exists: $TARGET" >&2; exit 1;
  }
done
mkdir "$RUN"
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit_code.txt"; date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
sha256sum "$0" > "$RUN/script_sha256.txt"
for step in $COPY_STEPS; do
  SRC="$SCRATCH/ckpt/${ARM}-s${SEED}-b8192-${RUN_TAG}/global_step_${step}/actor/huggingface"
  TARGET="$BASE/models/v3-${ARM}-s${SEED}-step${step}"
  cp -a "$SRC" "$TARGET"
  "$PY" - "$SRC" "$TARGET" "$RUN" "$PROJECT_GIT_SHA" <<'PY'
import hashlib, json, sys
from pathlib import Path
source, target, run = map(Path, sys.argv[1:4])
project_git_sha = sys.argv[4]
def hashes(root):
    result = {}
    for p in sorted(root.rglob('*')):
        if p.is_file():
            h = hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            result[str(p.relative_to(root))] = h.hexdigest()
    return result
a, b = hashes(source), hashes(target)
assert a == b, 'checkpoint copy SHA-256 mismatch'
assert 'model.safetensors' in b
sidecar = Path(str(target) + '.sha256')
with sidecar.open('x') as f:
    for name, digest in b.items():
        f.write(f'{digest}  {target / name}\n')
record = dict(project_git_sha=project_git_sha,
              verl_git_sha='6093e007cc341973c9d9a6fb3867a85976c7c458',
              source=str(source), target=str(target), source_sha256=a,
              target_sha256=b, verified=True)
(run / (target.name + '.json')).write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
PY
done

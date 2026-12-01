#!/usr/bin/env bash
#SBATCH --job-name=canonical-gsm8k-v2
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/USER/mismatch-lab/results/canonical-gsm8k-v2-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
RUN="$BASE/results/canonical-gsm8k-v2-${SLURM_JOB_ID:?}"
SOURCE="$SCRATCH/data/gsm8k"
DERIVED="$SCRATCH/data/gsm8k_strict_v2"
DEST="$BASE/data/gsm8k_strict/v2"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$SOURCE/train.parquet"
test -f "$SOURCE/test.parquet"
mkdir -p "$RUN" "$DERIVED"

for split in train test; do
  "$PY" "$BASE/code/prepare_gsm8k_strict.py" \
    --source "$SOURCE/$split.parquet" \
    --target "$DERIVED/$split.parquet" --version v2
done

"$PY" "$BASE/code/canonicalize_gsm8k.py" \
  --source-dir "$DERIVED" --destination-dir "$DEST" --version v2 \
  > "$RUN/canonicalize.json"

"$PY" - "$RUN" "$DEST" "$BASE" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

run, dest, base = map(Path, sys.argv[1:])
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
v1 = base / 'data/gsm8k_strict/v1'
v1_hashes = {'train': '4ec6b22d8fe5ac94049f40e00fa05bc0e8d2618a41543b66506943af0c82404b',
             'test': '8a56b8377b4a0e3d6efea7c0eae9bb51f3e6295d85592a80ba0ed52b8e343b64'}
for split, expected in v1_hashes.items():
    assert sha(v1 / f'{split}.parquet') == expected, f'v1 {split} changed'
dataset = json.loads((dest / 'dataset_manifest.json').read_text())
manifest = {
    'job_id': os.environ['SLURM_JOB_ID'],
    'status': 'COMPLETED',
    'project_git_sha': '936b14e9a74a82c24374640b6a55ca9d598f4e97',
    'verl_git_sha': '6093e007cc341973c9d9a6fb3867a85976c7c458',
    'prepare_code_sha256': sha(base / 'code/prepare_gsm8k_strict.py'),
    'canonicalize_code_sha256': sha(base / 'code/canonicalize_gsm8k.py'),
    'dataset_manifest_sha256': sha(dest / 'dataset_manifest.json'),
    'dataset': dataset,
    'v1_hashes_verified': v1_hashes,
    'gpu': None,
    'sampler': None,
    'resolved_config': {'version': 'v2', 'source_dir': '/disk/scratch/USER/mismatch-lab/data/gsm8k',
                        'destination_dir': str(dest), 'partition': '<partition>', 'cpus': 2, 'memory': '8G'},
}
(run / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({'job_id': manifest['job_id'], 'dataset': dataset, 'v1_hashes_verified': v1_hashes}, indent=2))
PY

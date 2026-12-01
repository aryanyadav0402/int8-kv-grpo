#!/usr/bin/env bash
# Preserve the existing E/P/F launchers; add the archived-weight identity record.
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
: "${ROLE:?}"
: "${MODEL_FOLDER:?}"
: "${MODEL_SIDECAR:?}"
[[ "$ROLE" = E4k || "$ROLE" = P4k || "$ROLE" = F8 || "$ROLE" = F16 ]]
[[ "$MODEL_FOLDER" =~ ^/disk/scratch/USER/mismatch-lab/ckpt/(S0C0|S0T0|S2C0|S2C1)-s(11|12|13)-b8192-v3/global_step_44/actor/huggingface$ ]]
case "$ROLE" in
  E4k) [[ "$MODEL_ID" = "$MODEL_FOLDER" ]]; LAUNCHER="$BASE/code/run_baseline.sh"; RUN="$BASE/results/baseline-${BASELINE_ID:?}-${SLURM_JOB_ID:?}" ;;
  P4k) [[ "$MODEL_PATH" = "$MODEL_FOLDER" ]]; LAUNCHER="$BASE/code/run_pass_rate.sh"; RUN="$BASE/results/pass-rate-${RUN_TAG:?}-${SLURM_JOB_ID:?}" ;;
  F8|F16) [[ "$MODEL" = "$MODEL_FOLDER" ]]; LAUNCHER="$BASE/phase1/run_phase1_config.sh"; RUN="$BASE/results/phase1/${CONFIG_ID:?}-${SLURM_JOB_ID:?}" ;;
esac
test "$(hostname -s)" = "<node>"
test -f "$RUN/submission_manifest.json"
"$SCRATCH/verl/.venv/bin/python" - "$MODEL_FOLDER" "$MODEL_SIDECAR" "$RUN" <<'PY'
import hashlib, sys
from pathlib import Path
folder, sidecar, run = map(Path, sys.argv[1:])
records = [line.split(maxsplit=1) for line in sidecar.read_text().splitlines() if line.strip()]
expected = [digest for digest, name in records if Path(name.removeprefix('*')).resolve() == (sidecar.parent / sidecar.name.removesuffix('.sha256') / 'model.safetensors').resolve()]
assert len(expected) == 1, 'copy sidecar must name exactly one model.safetensors'
h = hashlib.sha256()
with (folder / 'model.safetensors').open('rb') as f:
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
assert h.hexdigest() == expected[0], 'scratch model weight differs from verified home copy'
(run / 'model_sha256.txt').write_text(f'{h.hexdigest()}  {folder / "model.safetensors"}\n')
print('MODEL_HASH_MATCH', h.hexdigest(), flush=True)
PY
exec bash "$LAUNCHER"

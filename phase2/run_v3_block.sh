#!/usr/bin/env bash
#SBATCH --job-name=tk56-block
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --no-requeue
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --output=/home/USER/mismatch-lab/results/tk56-block-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
BLOCK="${BLOCK:?}"
TEST_MODE="${TEST_MODE:-0}"
[[ "$BLOCK" =~ ^[123]$ && "$TEST_MODE" =~ ^[01]$ ]]
# Case checked on 29 Oct: 3690754 was PENDING; block 1 starts with run 2.
case "$BLOCK" in
  1) TABLE='S2C0 11 withheld
S0C0 11 withheld
S0T0 11 withheld' ;;
  2) TABLE='S2C1 12 withheld
S0C0 12 withheld
S2C0 12 withheld
S0T0 12 withheld' ;;
  3) TABLE='S0T0 13 withheld
S2C0 13 withheld
S0C0 13 withheld
S2C1 13 withheld' ;;
esac
PROJECT_GIT_SHA="${PROJECT_GIT_SHA:?}"
[[ "$PROJECT_GIT_SHA" =~ ^[0-9a-f]{40}$ ]]
BLOCK_SUBMISSION_MANIFEST="${BLOCK_SUBMISSION_MANIFEST:?}"
test -f "$BLOCK_SUBMISSION_MANIFEST"
test "$(hostname -s)" = "<node>"
BLOCK_RUN="$BASE/results/tk56-block${BLOCK}-${SLURM_JOB_ID:?}"
[[ ! -e "$BLOCK_RUN" && ! -L "$BLOCK_RUN" ]]
mkdir "$BLOCK_RUN"
sha256sum "$0" > "$BLOCK_RUN/wrapper_sha256.txt"
printf 'step\tstart\tend\texit_code\n' > "$BLOCK_RUN/steps.tsv"
unset ROLLOUT_SEED PREFLIGHT_ONLY PREFLIGHT_DIR VAL_ONLY VLLM_DISABLED_KERNELS EXPECT_CONFIG_SHA256
export PROJECT_GIT_SHA
export STEPS=44 TOKEN_BUDGET=8192 SAMPLER_CHECK=1 MAX_RESPONSE=4096 LR=3e-6
export SAVE_MODE=hf_model SAVE_EVERY=22 MIN_FREE_GB=30 RUN_TAG=v3 COPY_STEPS='22 44'
export RUN_ARM_CODE_DIR="$BASE/code/tk55"
export DATA_DIR="$BASE/data/sail_math_1460/v2" VAL_DIR="$BASE/data/math_lighteval/v1-val500"
SRUN=(srun --input=none --nodes=1 --ntasks=1 --cpus-per-task=4 --exact --exclusive
      --kill-on-bad-exit=1 --oom-kill-step=1 --wait=5)
if [[ "$TEST_MODE" = 1 ]]; then
  SRUN+=(--gres=none --mem="${SLURM_MEM_PER_NODE:?}M")
else
  [[ "${SLURM_CPUS_PER_TASK:?}" = 4 && "${SLURM_MEM_PER_NODE:?}" = 98304 ]]
  SRUN+=(--gres=gpu:nvidia_rtx_a6000:1 --gpu-bind=single:1 --mem=96G)
fi
logged_step() {
  local name="$1" start end rc
  shift
  start=$(date -u +%FT%TZ)
  printf 'START %s %s\n' "$name" "$start"
  if "$@"; then rc=0; else rc=$?; fi
  end=$(date -u +%FT%TZ)
  printf '%s\t%s\t%s\t%s\n' "$name" "$start" "$end" "$rc" >> "$BLOCK_RUN/steps.tsv"
  printf 'END %s %s exit=%s\n' "$name" "$end" "$rc"
  return "$rc"
}
copy_arguments_only() {
  [[ "$ARM" =~ ^(S0C0|S0T0|S2C0|S2C1)$ && "$SEED" =~ ^[0-9]+$ ]]
  [[ "$RUN_TAG" = v3 && "$COPY_STEPS" = '22 44' && "$PROJECT_GIT_SHA" =~ ^[0-9a-f]{40}$ ]]
  local step
  for step in $COPY_STEPS; do
    printf 'COPY_ARGUMENTS_OK source=%s target=%s sidecar=%s\n' \
      "$SCRATCH/ckpt/${ARM}-s${SEED}-b8192-v3/global_step_${step}/actor/huggingface" \
      "$BASE/models/v3-${ARM}-s${SEED}-step${step}" \
      "$BASE/models/v3-${ARM}-s${SEED}-step${step}.sha256"
  done
}
mapfile -t ROWS <<< "$TABLE"
for row in "${ROWS[@]}"; do
  read -r ARM SEED EXPECT_CONFIG_SHA256 <<< "$row"
  export ARM SEED EXPECT_CONFIG_SHA256
  RUN_NAME="${ARM}-s${SEED}-b8192-v3"
  if [[ "$TEST_MODE" = 1 ]]; then
    export PREFLIGHT_ONLY=1 PREFLIGHT_DIR="$BLOCK_RUN/preflight-$RUN_NAME"
    RUN="$PREFLIGHT_DIR"
  else
    RUN="$BASE/results/run-arm-${RUN_NAME}-${SLURM_JOB_ID}"
  fi
  [[ ! -e "$RUN" && ! -L "$RUN" ]]
  mkdir "$RUN"
  # Derive a per-run manifest before the unchanged launcher can start.
  "$PY" - "$BLOCK_SUBMISSION_MANIFEST" "$RUN/submission_manifest.json" "$BLOCK_RUN" <<'PY'
import json, os, sys
from pathlib import Path
record = json.loads(Path(sys.argv[1]).read_text())
assert record['project_git_sha_at_submission'] == os.environ['PROJECT_GIT_SHA']
assert record['verl_git_sha'] == '6093e007cc341973c9d9a6fb3867a85976c7c458'
assert set(record['staged_code_sha256']) == {'run_arm.sh', 'arms.yaml', 'tree_hash.py'}
keys = ['ARM', 'SEED', 'EXPECT_CONFIG_SHA256', 'STEPS', 'TOKEN_BUDGET',
        'SAMPLER_CHECK', 'MAX_RESPONSE', 'LR', 'SAVE_MODE', 'SAVE_EVERY',
        'MIN_FREE_GB', 'RUN_TAG', 'COPY_STEPS', 'RUN_ARM_CODE_DIR', 'DATA_DIR',
        'VAL_DIR', 'PROJECT_GIT_SHA', 'PREFLIGHT_ONLY', 'PREFLIGHT_DIR']
record['resolved_submission_environment'] = {k: os.environ[k] for k in keys if k in os.environ}
record['block_result_dir'] = sys.argv[3]
with Path(sys.argv[2]).open('x') as stream:
    json.dump(record, stream, indent=2)
    stream.write('\n')
PY
  logged_step "train-$RUN_NAME" "${SRUN[@]}" bash "$BASE/code/tk55/run_arm.sh"
  if [[ "$TEST_MODE" = 1 ]]; then
    "$PY" - "$RUN/manifest.json" "$EXPECT_CONFIG_SHA256" <<'PY'
import json, sys
from pathlib import Path
actual = json.loads(Path(sys.argv[1]).read_text())['resolved_config_norm_sha256']
assert actual == sys.argv[2], (actual, sys.argv[2])
print(f'CONFIG_HASH_OK actual={actual} expected={sys.argv[2]}', flush=True)
PY
    logged_step "copy-$RUN_NAME" copy_arguments_only
  else
    logged_step "copy-$RUN_NAME" bash "$BASE/code/tk56/copy_run_checkpoints_block.sh"
  fi
done
"$PY" - "$BLOCK_RUN/steps.tsv" "${ROWS[@]}" <<'PYVERIFY'
import csv, sys
with open(sys.argv[1]) as stream:
    steps = list(csv.DictReader(stream, delimiter='\t'))
expected = []
for row in sys.argv[2:]:
    arm, seed, _ = row.split()
    name = f'{arm}-s{seed}-b8192-v3'
    expected.extend([f'train-{name}', f'copy-{name}'])
assert [step['step'] for step in steps] == expected, steps
assert all(step['exit_code'] == '0' for step in steps), steps
print('STEP_SEQUENCE_OK ' + ' -> '.join(expected), flush=True)
PYVERIFY

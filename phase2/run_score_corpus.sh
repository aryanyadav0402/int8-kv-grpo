#!/usr/bin/env bash
#SBATCH --job-name=tk57-corpus
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --nice=100
#SBATCH --no-requeue
#SBATCH --output=/home/USER/mismatch-lab/results/tk57-%j.out
# TK-57: score one model on D25's common corpus with score_fixed_text.py --part corpus, staged as $SCRIPT.
# Every input comes from the environment: export the variables in the submitting shell, then submit with
#     sbatch --export=ALL phase2/run_score_corpus.sh
# EXPECTED_WEIGHTS is JSON with commas, and sbatch splits --export=A=x,B=y on commas, so never put it inside
# --export=...; export it first, e.g.
#     export EXPECTED_WEIGHTS='{"model-00001-of-00002.safetensors": "<sha256>", "model-00002-of-00002.safetensors": "<sha256>"}'
#   NAME                 run folder $BASE/results/tk57-$NAME-$SLURM_JOB_ID; the job refuses one that exists
#   SCORER               NAME=/absolute/model/folder
#   EXPECTED_WEIGHTS     JSON object: weight file name -> SHA-256 (checked here, then by the scorer)
#   EXPECTED_SCRIPT_SHA  SHA-256 of the scorer to run; on a mismatch with $SCRIPT the job stops before its run folder
#   PROJECT_GIT_SHA      the 40-hex commit the scorer was staged from
#   CHECKS               none (default) or v123
#   CORPUS_SMOKE         0 (default) or 1
#   OWN_PROBE            the model's own F8 probe folder, for G2
#   NO_OWN_PROBE         1 to skip G2 explicitly (default 0); a full CHECKS=v123 job needs OWN_PROBE or this
#   OWN_PROBE_NOTE       recorded with G2 when G2 is not run
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
SCRIPT="$BASE/code/tk57/score_fixed_text.py"
NAME="${NAME:?}"
SCORER="${SCORER:?}"
EXPECTED_WEIGHTS="${EXPECTED_WEIGHTS:?}"
EXPECTED_SCRIPT_SHA="${EXPECTED_SCRIPT_SHA:?}"
PROJECT_GIT_SHA="${PROJECT_GIT_SHA:?}"
CHECKS="${CHECKS:-none}"
CORPUS_SMOKE="${CORPUS_SMOKE:-0}"
OWN_PROBE="${OWN_PROBE:-}"
NO_OWN_PROBE="${NO_OWN_PROBE:-0}"
OWN_PROBE_NOTE="${OWN_PROBE_NOTE:-not requested}"
[[ "$NAME" =~ ^[A-Za-z0-9_-]+$ && "$SCORER" = *=/* && "$PROJECT_GIT_SHA" =~ ^[0-9a-f]{40}$ ]]
[[ "$EXPECTED_SCRIPT_SHA" =~ ^[0-9a-f]{64}$ ]]
[[ "$CHECKS" = none || "$CHECKS" = v123 ]]
[[ "$CORPUS_SMOKE" = 0 || "$CORPUS_SMOKE" = 1 ]]
[[ "$NO_OWN_PROBE" = 0 || "$NO_OWN_PROBE" = 1 ]]
export NAME SCORER EXPECTED_WEIGHTS EXPECTED_SCRIPT_SHA CHECKS CORPUS_SMOKE OWN_PROBE NO_OWN_PROBE OWN_PROBE_NOTE
RUN="$BASE/results/tk57-${NAME}-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -x "$PY"
SCRIPT_SHA="$(sha256sum "$SCRIPT" | cut -d' ' -f1)"
[[ "$SCRIPT_SHA" = "$EXPECTED_SCRIPT_SHA" ]] || {
  echo "scorer SHA-256 mismatch: $SCRIPT is $SCRIPT_SHA, EXPECTED_SCRIPT_SHA is $EXPECTED_SCRIPT_SHA" >&2; exit 1; }
# EXPECTED_WEIGHTS must arrive whole, as a JSON object of weight file -> SHA-256 (see the header on --export=ALL).
"$PY" -I -c 'import json, os, re; w = json.loads(os.environ["EXPECTED_WEIGHTS"])
assert isinstance(w, dict) and w
for k, v in w.items(): assert k.endswith(".safetensors") and re.fullmatch("[0-9a-f]{64}", v), k' || {
  echo "EXPECTED_WEIGHTS is not a JSON object of weight file -> SHA-256 (see the header on --export=ALL)" >&2; exit 1; }
[[ ! -e "$RUN" && ! -L "$RUN" ]] || { echo "run folder already exists: $RUN" >&2; exit 1; }
mkdir "$RUN"
sha256sum "$0" "$SCRIPT" > "$RUN/scripts_sha256.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit_code.txt"; date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$BASE/code/tk57:$SCRATCH/verl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_LOGGING_LEVEL=INFO VLLM_BATCH_INVARIANT=0 PROJECT_GIT_SHA
ARGS=(--part corpus --scorer "$SCORER" --expected-weights "$EXPECTED_WEIGHTS"
      --checks "$CHECKS" --out "$RUN" --own-probe-note "$OWN_PROBE_NOTE")
if [[ "$CORPUS_SMOKE" = 1 ]]; then ARGS+=(--corpus-smoke); fi
if [[ -n "$OWN_PROBE" ]]; then ARGS+=(--own-probe "$OWN_PROBE"); fi
if [[ "$NO_OWN_PROBE" = 1 ]]; then ARGS+=(--no-own-probe); fi
printf '%q ' "$PY" "$SCRIPT" "${ARGS[@]}" > "$RUN/command.txt"
printf '\n' >> "$RUN/command.txt"
"$PY" - "$RUN/submission_manifest.json" <<'PY'
import json, os, sys
from pathlib import Path
keys = ('NAME', 'SCORER', 'EXPECTED_WEIGHTS', 'EXPECTED_SCRIPT_SHA', 'PROJECT_GIT_SHA', 'CHECKS',
        'CORPUS_SMOKE', 'OWN_PROBE', 'NO_OWN_PROBE', 'OWN_PROBE_NOTE')
record = dict(project_git_sha=os.environ['PROJECT_GIT_SHA'],
    verl_git_sha='6093e007cc341973c9d9a6fb3867a85976c7c458', job_id=os.environ['SLURM_JOB_ID'],
    gpu='NVIDIA RTX A6000', sampler='teacher forcing; raw log-probs before forcing saved tokens',
    resolved_submission_environment={k: os.environ.get(k) for k in keys},
    input_hashes='TK-53 parquet hashes asserted; weight hashes asserted per provenance',
    resolved_config=dict(dtype='bfloat16', backend='TRITON_ATTN', seed=42,
        prefix_caching=False, max_num_seqs=256, max_model_len=6144, gpu_memory_utilization=.65,
        enable_chunked_prefill=True, max_num_batched_tokens=16384,
        int8_alt=dict(order='reverse', max_num_seqs=128, max_num_batched_tokens=8192)),
    scripts_sha256=Path(sys.argv[1]).with_name('scripts_sha256.txt').read_text(),
    command=Path(sys.argv[1]).with_name('command.txt').read_text())
with open(sys.argv[1], 'x') as stream:
    json.dump(record, stream, indent=2)
PY
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
"$PY" "$SCRIPT" "${ARGS[@]}" 2>&1 | tee "$RUN/run.log"
sha256sum "$RUN/corpus.json" > "$RUN/corpus_sha256.txt"

#!/usr/bin/env bash
#SBATCH --job-name=tk54-score-fixed-text
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/USER/mismatch-lab/results/tk54-%j.out
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
PY="$SCRATCH/verl/.venv/bin/python"
SCRIPT="$BASE/code/tk54/score_fixed_text.py"
PART="${PART:?}"
[[ "$PART" = smoke || "$PART" = gates ]] || { echo "invalid PART: $PART" >&2; exit 1; }
RUN="$BASE/results/tk54-${PART}-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
test -x "$PY"
[[ ! -e "$RUN" && ! -L "$RUN" ]] || { echo "run folder already exists: $RUN" >&2; exit 1; }
mkdir "$RUN"
sha256sum "$0" "$SCRIPT" > "$RUN/scripts_sha256.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"
trap 'rc=$?; printf "%s\n" "$rc" > "$RUN/exit_code.txt"; date -u +%FT%TZ > "$RUN/end_time.txt"' EXIT
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$BASE/code/tk54:$SCRATCH/verl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_LOGGING_LEVEL=INFO VLLM_BATCH_INVARIANT=0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
"$PY" - "$RUN/submission_manifest.json" "$PART" <<'PY'
import json, os, sys
from pathlib import Path
json.dump(dict(project_git_sha='b39fc4adecfe82b4eef1ca13c76311ad188db003',
               verl_git_sha='6093e007cc341973c9d9a6fb3867a85976c7c458',
               job_id=os.environ['SLURM_JOB_ID'], part=sys.argv[2], gpu='NVIDIA RTX A6000',
               sampler='teacher forcing; raw log-probs before forcing saved tokens',
               input_hashes='asserted and recorded per score in engine_config.json and summary.json',
               resolved_config=dict(dtype='bfloat16',backend='TRITON_ATTN',prefix_caching=False,
                                    max_num_seqs=256,max_model_len=6144,gpu_memory_utilization=.65,
                                    enable_chunked_prefill=True,max_num_batched_tokens=16384),
               scripts_sha256=Path(sys.argv[1]).with_name('scripts_sha256.txt').read_text()),open(sys.argv[1],'w'),indent=2)
PY
"$PY" "$SCRIPT" --part "$PART" --out "$RUN"
sha256sum "$RUN/gates.json" > "$RUN/gates_sha256.txt"

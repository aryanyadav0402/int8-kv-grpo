#!/usr/bin/env bash
#SBATCH --job-name=mismatch-pass-rate
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/pass-rate-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
MAX_TOKENS="${MAX_TOKENS:?set response cap}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:?set context length}"
RUN_TAG="${RUN_TAG:?set run tag}"
[[ "$RUN_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]
[[ "$MAX_TOKENS" =~ ^[0-9]+$ && "$MAX_MODEL_LEN" =~ ^[0-9]+$ ]]
QUANT="${QUANT:-}"
KV_DTYPE="${KV_DTYPE:-}"
ATTN_BACKEND="${ATTN_BACKEND:-}"
DISABLED_KERNELS="${DISABLED_KERNELS:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
EAGER="${EAGER:-1}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
[[ "$QUANT" = "" || "$QUANT" = fp8 ]]
[[ "$KV_DTYPE" = "" || "$KV_DTYPE" = fp8 || "$KV_DTYPE" = int8_per_token_head || "$KV_DTYPE" = int4_per_token_head ]]
[[ "$ATTN_BACKEND" = "" || "$ATTN_BACKEND" = TRITON_ATTN ]]
[[ "$DISABLED_KERNELS" = "" || "$DISABLED_KERNELS" = CutlassFP8ScaledMMLinearKernel ]]
[[ "$EAGER" = 0 || "$EAGER" = 1 ]]
DATA_DIR="$BASE/data/sail_math_1460/v2"
RUN="$BASE/results/pass-rate-${RUN_TAG}-${SLURM_JOB_ID:?}"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$DATA_DIR/train.parquet"
test -f "$DATA_DIR/dataset_manifest.json"
test -f "$RUN/submission_manifest.json"
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=INFO
if [[ -n "$DISABLED_KERNELS" ]]; then
  export VLLM_DISABLED_KERNELS="$DISABLED_KERNELS"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"

ARGS=(--model "$MODEL_PATH" --data-file "$DATA_DIR/train.parquet"
  --dataset-manifest "$DATA_DIR/dataset_manifest.json"
  --n-prompts 256 --samples 8 --temperature 1.0 --top-p 1.0 --top-k -1
  --max-tokens "$MAX_TOKENS" --max-model-len "$MAX_MODEL_LEN"
  --seed 42 --subset-seed 0 --no-thinking --out "$RUN")
[[ -z "$QUANT" ]] || ARGS+=(--quantization "$QUANT")
[[ -z "$KV_DTYPE" ]] || ARGS+=(--kv-cache-dtype "$KV_DTYPE")
[[ -z "$ATTN_BACKEND" ]] || ARGS+=(--attention-backend "$ATTN_BACKEND")
[[ "$MAX_NUM_SEQS" = 256 ]] || ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
[[ "$GPU_MEM_UTIL" = 0.65 ]] || ARGS+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
[[ "$EAGER" = 1 ]] || ARGS+=(--no-enforce-eager)
squeue -w "<node>" > "$RUN/queue_start.txt"
"$PY" "$BASE/code/sampled_pass_rate.py" "${ARGS[@]}" > "$RUN/run.log" 2>&1
squeue -w "<node>" > "$RUN/queue_end.txt"
date -u +%FT%TZ > "$RUN/end_time.txt"
"$PY" - "$RUN" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
path = run / "manifest.json"
data = json.loads(path.read_text())
data["gpu"] = (run / "gpu.txt").read_text().strip()
data["start_time_utc"] = (run / "start_time.txt").read_text().strip()
data["end_time_utc"] = (run / "end_time.txt").read_text().strip()
path.write_text(json.dumps(data, indent=2) + "\n")
PY

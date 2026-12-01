#!/usr/bin/env bash
#SBATCH --job-name=mismatch-p1-config
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/phase1-config-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
: "${CONFIG_ID:?}"
: "${DATASET_MANIFEST:?}"
: "${DTYPE:?}"
: "${MAX_TOKENS:?}"
: "${MAX_MODEL_LEN:?}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:--1}"
RETURN_SAMPLING_MASK="${RETURN_SAMPLING_MASK:-0}"
QUANT="${QUANT:-}"
KV_DTYPE="${KV_DTYPE:-}"
ATTN_BACKEND="${ATTN_BACKEND:-}"
DISABLED_KERNELS="${DISABLED_KERNELS:-}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
[[ "$QUANT" = "" || "$QUANT" = fp8 ]] || { echo "invalid QUANT: $QUANT" >&2; exit 1; }
[[ "$KV_DTYPE" = "" || "$KV_DTYPE" = int8_per_token_head || "$KV_DTYPE" = int4_per_token_head ]] || { echo "invalid KV_DTYPE: $KV_DTYPE" >&2; exit 1; }
[[ "$ATTN_BACKEND" = "" || "$ATTN_BACKEND" = TRITON_ATTN ]] || { echo "invalid ATTN_BACKEND: $ATTN_BACKEND" >&2; exit 1; }
[[ "$DISABLED_KERNELS" = "" || "$DISABLED_KERNELS" = CutlassFP8ScaledMMLinearKernel ]] || { echo "invalid DISABLED_KERNELS: $DISABLED_KERNELS" >&2; exit 1; }
[[ "$CONFIG_ID" =~ ^[a-z0-9-]+$ ]] || { echo "invalid CONFIG_ID: $CONFIG_ID" >&2; exit 1; }
[[ "$DATASET_MANIFEST" = /* ]] || { echo "DATASET_MANIFEST must be absolute" >&2; exit 1; }
[[ "$DTYPE" = bfloat16 || "$DTYPE" = float16 ]] || { echo "invalid DTYPE: $DTYPE" >&2; exit 1; }
if [[ "$MODEL" != Qwen/Qwen3-1.7B ]]; then
  [[ ( "$MODEL" =~ ^/disk/scratch/USER/mismatch-lab/ckpt/[A-Za-z0-9._-]+/global_step_[0-9]+/actor/huggingface$ || "$MODEL" =~ ^/disk/scratch/USER/mismatch-lab/models/[A-Za-z0-9._-]+$ ) && "$MODEL" != *".."* ]] || { echo "invalid MODEL: $MODEL" >&2; exit 1; }
fi
RUN="$BASE/results/phase1/${CONFIG_ID}-${SLURM_JOB_ID:?}"
test "$(hostname -s)" = "<node>"
if [[ "$MODEL" != Qwen/Qwen3-1.7B ]]; then
  [[ -f "$MODEL/config.json" && -f "$MODEL/tokenizer.json" && -f "$MODEL/model.safetensors" ]] || { echo "invalid MODEL: $MODEL" >&2; exit 1; }
fi
test -x "$PY"
test -f "$DATASET_MANIFEST"
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf"
printf 'CONFIG_ID=%s\nDATASET_MANIFEST=%s\nDTYPE=%s\nMAX_TOKENS=%s\nMAX_MODEL_LEN=%s\nTOP_P=%s\nTOP_K=%s\nRETURN_SAMPLING_MASK=%s\nQUANT=%s\nKV_DTYPE=%s\nATTN_BACKEND=%s\nDISABLED_KERNELS=%s\nMODEL=%s\n' \
  "$CONFIG_ID" "$DATASET_MANIFEST" "$DTYPE" "$MAX_TOKENS" "$MAX_MODEL_LEN" \
  "$TOP_P" "$TOP_K" "$RETURN_SAMPLING_MASK" \
  "$QUANT" "$KV_DTYPE" "$ATTN_BACKEND" "$DISABLED_KERNELS" "$MODEL" > "$RUN/config_env.txt"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache" TMPDIR="$SCRATCH/tmp"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONPATH="$BASE/code:$VERL"
export VERL_ROOT="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=INFO
if [[ -n "$DISABLED_KERNELS" ]]; then
  export VLLM_DISABLED_KERNELS="$DISABLED_KERNELS"
fi
WRITER_ARGS=()
if [[ -n "$QUANT" ]]; then WRITER_ARGS+=(--quantization "$QUANT"); fi
if [[ -n "$KV_DTYPE" ]]; then WRITER_ARGS+=(--kv_cache_dtype "$KV_DTYPE"); fi
if [[ -n "$ATTN_BACKEND" ]]; then WRITER_ARGS+=(--attention_backend "$ATTN_BACKEND"); fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"
if [[ "$MODEL" != Qwen/Qwen3-1.7B ]]; then
  sha256sum "$MODEL/model.safetensors" > "$RUN/model_sha256.txt"
fi

"$PY" "$BASE/phase1/gen_vllm.py" \
  --model "$MODEL" --dataset_manifest "$DATASET_MANIFEST" \
  --chat_template_kwargs '{"enable_thinking":false}' \
  --dtype "$DTYPE" --max_tokens "$MAX_TOKENS" --max_model_len "$MAX_MODEL_LEN" \
  --top_p "$TOP_P" --top_k "$TOP_K" --return_sampling_mask "$RETURN_SAMPLING_MASK" \
  --out "$RUN/$CONFIG_ID" ${WRITER_ARGS[@]+"${WRITER_ARGS[@]}"} \
  > "$RUN/generation.log" 2>&1

"$PY" "$BASE/phase1/recompute_trainer.py" \
  --model "$MODEL" \
  --dtype "$DTYPE" --in "$RUN/$CONFIG_ID/rollouts.parquet" \
  --out "$RUN/scored" \
  > "$RUN/recompute.log" 2>&1

test -d "$SCRATCH/analysis-extras"
PYTHONPATH="$SCRATCH/analysis-extras:$PYTHONPATH" "$PY" -c \
  'import matplotlib, numpy; matplotlib.use("Agg"); import matplotlib.pyplot; print(matplotlib.__version__, numpy.__version__, numpy.__file__)' \
  > "$RUN/import_check.txt" 2> "$RUN/import_check.err"
read -r MPL_VERSION NUMPY_VERSION NUMPY_FILE < "$RUN/import_check.txt"
[[ "$NUMPY_VERSION" = 2.4.6 && "$NUMPY_FILE" = "$VERL/.venv/"* ]]
test -z "$(find "$SCRATCH/analysis-extras" -maxdepth 1 -iname 'numpy*' -print -quit)"
PYTHONPATH="$SCRATCH/analysis-extras:$PYTHONPATH" "$PY" "$BASE/phase1/analyze_phase1.py" \
  --in "$RUN/scored/scored.parquet" \
  --out "$RUN/analysis" \
  > "$RUN/analysis.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

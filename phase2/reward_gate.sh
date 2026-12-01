#!/usr/bin/env bash
#SBATCH --job-name=mismatch-reward-gate
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/gate-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
GATE_ID="${GATE_ID:?set a short gate name}"
MODEL_ID="${MODEL_ID:?set Hugging Face model id}"
DATA_DIR="${DATA_DIR:?set the dataset directory}"
MAX_RESPONSE="${MAX_RESPONSE:?set response cap}"
MAX_PROMPT="${MAX_PROMPT:-1024}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:?set context length}"
NO_THINK="${NO_THINK:-0}"
SAMPLER_CHECK="${SAMPLER_CHECK:-0}"
FP16="${FP16:-0}"
STEPS="${STEPS:-1}"
FP16_REPORT_OVERRIDE="${FP16_REPORT_OVERRIDE:-0}"
RUN="$BASE/results/gate-${GATE_ID}-${SLURM_JOB_ID:?}"

if [[ "$FP16" = 1 && "$FP16_REPORT_OVERRIDE" = 1 ]]; then
  echo "FP16=1 and FP16_REPORT_OVERRIDE=1 cannot be combined" >&2
  exit 1
fi

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$DATA_DIR/train.parquet"
test -f "$DATA_DIR/test.parquet"
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf" "$SCRATCH/ray"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" RAY_TMPDIR="$SCRATCH/ray"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0

sha256sum "$DATA_DIR/train.parquet" "$DATA_DIR/test.parquet" > "$RUN/data.sha256"
if [[ -f "$DATA_DIR/dataset_manifest.json" ]]; then
  cp "$DATA_DIR/dataset_manifest.json" "$RUN/dataset_manifest.json"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"

ARGS=(
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
  algorithm.rollout_correction.rollout_is=null algorithm.rollout_correction.rollout_rs=null
  algorithm.rollout_correction.bypass_mode=false
  data.train_files="$DATA_DIR/train.parquet" data.val_files="$DATA_DIR/test.parquet"
  data.train_batch_size=4 data.max_prompt_length="$MAX_PROMPT"
  data.max_response_length="$MAX_RESPONSE" data.filter_overlong_prompts=true
  data.truncation=error data.dataloader_num_workers=2
  actor_rollout_ref.model.path="$MODEL_ID"
  actor_rollout_ref.model.use_remove_padding=true
  actor_rollout_ref.model.enable_gradient_checkpointing=true
  actor_rollout_ref.actor.optim.lr=1e-6
  actor_rollout_ref.actor.ppo_mini_batch_size=4
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.use_kl_loss=false
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.use_dynamic_bsz=true
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.n=2
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.calculate_log_probs=true
  actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
  actor_rollout_ref.rollout.enable_prefix_caching=true
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.max_num_seqs=8
  actor_rollout_ref.rollout.gpu_memory_utilization=0.25
  actor_rollout_ref.rollout.enforce_eager=true
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.fsdp_config.param_offload=true
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  trainer.use_v1=false trainer.nnodes=1 trainer.n_gpus_per_node=1
  'trainer.logger=[console]'
  trainer.project_name=mismatch_lab trainer.experiment_name="gate_${GATE_ID}"
  trainer.total_training_steps="$STEPS" trainer.val_before_train=false
  trainer.test_freq=-1 trainer.save_freq=-1 trainer.resume_mode=disable
  trainer.rollout_data_dir="$RUN/rollouts"
  ray_kwargs.ray_init.runtime_env.py_executable=null
)
if [[ "$NO_THINK" = 1 ]]; then
  ARGS+=(+data.apply_chat_template_kwargs.enable_thinking=false)
fi
ARGS+=('++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_FLASHINFER_SAMPLER="0"')
if [[ "$SAMPLER_CHECK" = 1 ]]; then
  ARGS+=('++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO')
fi
if [[ "$FP16" = 1 ]]; then
  ARGS+=(
    actor_rollout_ref.rollout.dtype=float16
    ++actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16
    ++actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32
    ++actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32
    ++actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=fp16
    ++actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=fp32
    ++actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=fp32
  )
fi
if [[ "$FP16_REPORT_OVERRIDE" = 1 ]]; then
  ARGS+=(
    actor_rollout_ref.rollout.dtype=float16
    actor_rollout_ref.actor.fsdp_config.dtype=float16
  )
fi
printf '%s\n' "${ARGS[@]}" > "$RUN/overrides.txt"
cd "$VERL"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" --cfg job > "$RUN/resolved_config.yaml" 2> "$RUN/config.err"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" > "$RUN/train.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

"$PY" "$BASE/code/summarize_reward_gate.py" \
  --run "$RUN" --model "$MODEL_ID" --dataset "$DATA_DIR" \
  --max-response "$MAX_RESPONSE" --no-thinking "$NO_THINK"
"$PY" - "$RUN/manifest.json" "$FP16" "$SAMPLER_CHECK" "$STEPS" "$FP16_REPORT_OVERRIDE" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads(path.read_text())
manifest["FP16"] = sys.argv[2]
manifest["SAMPLER_CHECK"] = sys.argv[3]
manifest["STEPS"] = sys.argv[4]
manifest["FP16_REPORT_OVERRIDE"] = sys.argv[5]
path.write_text(json.dumps(manifest, indent=2) + "\n")
PY

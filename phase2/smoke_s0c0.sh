#!/usr/bin/env bash
#SBATCH --job-name=mismatch-s0c0-smoke
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/slurm-%j.out

set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
UV="$BASE/.bootstrap-venv/bin/uv"
RUN="$BASE/results/smoke-s0c0-${SLURM_JOB_ID:?}"
MODEL="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
START_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf" "$SCRATCH/ray"
export HF_HOME="$SCRATCH/hf"
export XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp"
export RAY_TMPDIR="$SCRATCH/ray"
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTHONPATH="$VERL"

if [[ "$(hostname -s)" != "<node>" ]]; then
    echo "Expected <node> scratch, got $(hostname -s)" >&2
    exit 2
fi
if [[ ! -x "$PY" || ! -f "$SCRATCH/data/gsm8k/train.parquet" || ! -f "$SCRATCH/data/gsm8k/test.parquet" ]]; then
    echo "Staged Python or GSM8K parquets are missing" >&2
    exit 2
fi

"$UV" pip freeze --python "$PY" > "$RUN/freeze.txt"
sha256sum "$RUN/freeze.txt" > "$RUN/freeze.sha256"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
printf '%s\n' "$START_TIME" > "$RUN/start_time.txt"

ARGS=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=false
    algorithm.rollout_correction.rollout_is=null
    algorithm.rollout_correction.rollout_rs=null
    algorithm.rollout_correction.bypass_mode=false
    data.train_files="$SCRATCH/data/gsm8k/train.parquet"
    data.val_files="$SCRATCH/data/gsm8k/test.parquet"
    data.train_batch_size=8
    data.max_prompt_length=512
    data.max_response_length=256
    data.filter_overlong_prompts=true
    data.truncation=error
    data.dataloader_num_workers=2
    actor_rollout_ref.model.path="$MODEL"
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.enable_gradient_checkpointing=true
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.use_kl_loss=false
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_dynamic_bsz=true
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1024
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
    actor_rollout_ref.rollout.max_model_len=768
    actor_rollout_ref.rollout.max_num_seqs=16
    actor_rollout_ref.rollout.gpu_memory_utilization=0.25
    actor_rollout_ref.rollout.enforce_eager=true
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.fsdp_config.param_offload=true
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    trainer.use_v1=false
    trainer.nnodes=1
    trainer.n_gpus_per_node=1
    trainer.logger='["console"]'
    trainer.project_name=mismatch_lab
    trainer.experiment_name=s0c0_smoke
    trainer.total_training_steps=5
    trainer.val_before_train=false
    trainer.test_freq=-1
    trainer.save_freq=-1
    trainer.resume_mode=disable
    ray_kwargs.ray_init.runtime_env.py_executable=null
)

cd "$VERL"
printf '%s\n' "${ARGS[@]}" > "$RUN/overrides.txt"
set +e
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" --cfg job > "$RUN/resolved_config.yaml" 2> "$RUN/config.err"
CONFIG_EXIT=$?
if (( CONFIG_EXIT == 0 )); then
    "$PY" -m verl.trainer.main_ppo "${ARGS[@]}" > "$RUN/train.log" 2>&1
    TRAIN_EXIT=$?
else
    TRAIN_EXIT=125
fi
set -e
END_TIME="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

export RUN START_TIME END_TIME CONFIG_EXIT TRAIN_EXIT MODEL BASE VERL
python3 - <<'PY'
import json
import os
from pathlib import Path

run = Path(os.environ["RUN"])
base = Path(os.environ["BASE"])
def read(name):
    path = run / name
    return path.read_text() if path.exists() else None

payload = {
    "run_id": run.name,
    "arm": "S0C0",
    "seed": 42,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "node": os.environ.get("SLURMD_NODENAME"),
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "model": os.environ["MODEL"],
    "code_commit": (base / "code_commit.txt").read_text().strip() if (base / "code_commit.txt").exists() else None,
    "verl_commit": "6093e007cc341973c9d9a6fb3867a85976c7c458",
    "start_time_utc": os.environ["START_TIME"],
    "end_time_utc": os.environ["END_TIME"],
    "config_exit": int(os.environ["CONFIG_EXIT"]),
    "train_exit": int(os.environ["TRAIN_EXIT"]),
    "gpu": read("gpu.txt"),
    "freeze_sha256": read("freeze.sha256"),
    "overrides": read("overrides.txt"),
    "resolved_config_yaml": read("resolved_config.yaml"),
}
(run / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
PY

echo "Run directory: $RUN"
echo "Config exit: $CONFIG_EXIT; train exit: $TRAIN_EXIT"
exit "$TRAIN_EXIT"

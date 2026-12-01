#!/usr/bin/env bash
#SBATCH --job-name=mismatch-smoke-followup
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/slurm-%j.out
set -Eeuo pipefail

MODE="${1:?use diagnostic or recovery}"
BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
RUN="$BASE/results/${MODE}-s0c0-${SLURM_JOB_ID:?}"
MODEL=Qwen/Qwen3-1.7B

case "$MODE" in
  diagnostic) MAX_RESPONSE=256; STEPS=1; MAX_MODEL_LEN=768; ACTOR_MAX_TOKENS=1024 ;;
  recovery) MAX_RESPONSE=1024; STEPS=5; MAX_MODEL_LEN=1536; ACTOR_MAX_TOKENS=2048 ;;
  strict_recovery) MAX_RESPONSE=1024; STEPS=5; MAX_MODEL_LEN=1536; ACTOR_MAX_TOKENS=2048 ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac

mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf" "$SCRATCH/ray"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" RAY_TMPDIR="$SCRATCH/ray"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$SCRATCH/data/gsm8k/train.parquet"
DATA_DIR="$SCRATCH/data/gsm8k"
if [[ "$MODE" = strict_recovery ]]; then
  DATA_DIR="$SCRATCH/data/gsm8k_strict"
  for split in train test; do
    "$PY" "$BASE/code/prepare_gsm8k_strict.py" \
      --source "$SCRATCH/data/gsm8k/$split.parquet" \
      --target "$DATA_DIR/$split.parquet"
  done
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"

if [[ "$MODE" = recovery || "$MODE" = strict_recovery ]]; then
  "$PY" - "$DATA_DIR/train.parquet" "$RUN/prompt_check.json" <<'PY'
import json, sys
import pyarrow.parquet as pq
from transformers import AutoTokenizer

row = pq.read_table(sys.argv[1]).slice(0, 1).to_pylist()[0]
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-1.7B')
messages = row['prompt']
default = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
no_think = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
assert default != no_think, 'enable_thinking=False did not change the prompt'
with open(sys.argv[2], 'w') as f:
    json.dump({'default_suffix': default[-120:], 'no_think_suffix': no_think[-120:],
               'changed': True}, f, indent=2)
PY
fi

ARGS=(
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
  algorithm.rollout_correction.rollout_is=null algorithm.rollout_correction.rollout_rs=null
  algorithm.rollout_correction.bypass_mode=false
  data.train_files="$DATA_DIR/train.parquet"
  data.val_files="$DATA_DIR/test.parquet"
  data.train_batch_size=8 data.max_prompt_length=512
  data.max_response_length="$MAX_RESPONSE" data.filter_overlong_prompts=true
  data.truncation=error data.dataloader_num_workers=2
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
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$ACTOR_MAX_TOKENS"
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
  actor_rollout_ref.rollout.max_num_seqs=16
  actor_rollout_ref.rollout.gpu_memory_utilization=0.25
  actor_rollout_ref.rollout.enforce_eager=true
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.ref.fsdp_config.param_offload=true
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  trainer.use_v1=false trainer.nnodes=1 trainer.n_gpus_per_node=1
  'trainer.logger=[console]'
  trainer.project_name=mismatch_lab
  trainer.experiment_name="s0c0_${MODE}"
  trainer.total_training_steps="$STEPS"
  trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1
  trainer.resume_mode=disable
  trainer.rollout_data_dir="$RUN/rollouts"
  ray_kwargs.ray_init.runtime_env.py_executable=null
)
if [[ "$MODE" = recovery || "$MODE" = strict_recovery ]]; then
  ARGS+=(+data.apply_chat_template_kwargs.enable_thinking=false)
fi
printf '%s\n' "${ARGS[@]}" > "$RUN/overrides.txt"
cd "$VERL"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" --cfg job > "$RUN/resolved_config.yaml" 2> "$RUN/config.err"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" > "$RUN/train.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"

"$PY" - "$RUN" <<'PY'
import json, re, sys
from pathlib import Path

run = Path(sys.argv[1])
text = (run / 'train.log').read_text(errors='replace')
steps = {}
for line in text.splitlines():
    if 'training/global_step:' not in line:
        continue
    m = re.search(r'training/global_step:(\d+)', line)
    if not m:
        continue
    step = int(m.group(1))
    values = {}
    for key in ('critic/rewards/mean', 'response_length/mean', 'response_length/clip_ratio',
                'training/rollout_probs_diff_mean'):
        match = re.search(re.escape(key) + r':([-+\d.eE]+)', line)
        if match:
            values[key] = float(match.group(1))
    steps[step] = values
samples = []
dump = run / 'rollouts' / '1.jsonl'
if dump.exists():
    samples = [json.loads(line) for line in dump.read_text().splitlines()[:5]]
if samples:
    with (run / 'sample_responses.txt').open('w') as f:
        for index, sample in enumerate(samples, 1):
            f.write(f"=== response {index}; score={sample['score']} ===\n")
            f.write(sample['output'] + '\n\n')
summary = {'run': run.name, 'steps': steps, 'step1_pass': steps.get(1, {}).get('critic/rewards/mean', 0) > 0,
           'first_five': samples, 'metric_keys_present': {
               'training/rollout_probs_diff_mean': 'training/rollout_probs_diff_mean' in text,
               'rollout_corr/': 'rollout_corr/' in text}}
(run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({'run': run.name, 'steps': steps, 'step1_pass': summary['step1_pass'],
                  'samples': len(samples)}, indent=2))
for index, sample in enumerate(samples, 1):
    print(f"=== response {index}; score={sample['score']} ===")
    print(sample['output'])
PY

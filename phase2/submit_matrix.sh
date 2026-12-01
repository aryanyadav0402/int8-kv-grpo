#!/usr/bin/env bash
# Run on the <login-host> head node. This file only submits Slurm jobs.
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
CODE="$BASE/code"
DATA="$BASE/data"

submit_gate() {
  local id="$1" model="$2" dataset="$3" response="$4" prompt="$5" context="$6" no_think="$7"
  sbatch --export="ALL,GATE_ID=$id,MODEL_ID=$model,DATA_DIR=$DATA/$dataset,MAX_RESPONSE=$response,MAX_PROMPT=$prompt,MAX_MODEL_LEN=$context,NO_THINK=$no_think" \
    "$CODE/reward_gate.sh"
}

submit_baseline() {
  local id="$1" model="$2" dataset="$3" response="$4" context="$5" no_think="$6"
  sbatch --export="ALL,BASELINE_ID=$id,MODEL_ID=$model,DATA_DIR=$DATA/$dataset,MAX_RESPONSE=$response,MAX_MODEL_LEN=$context,NO_THINK=$no_think" \
    "$CODE/run_baseline.sh"
}

# The Qwen3 strict GSM8K baseline was submitted separately as job 3662169.
submit_gate qwen3-gsm8k Qwen/Qwen3-1.7B gsm8k_strict/v1 1024 512 1536 1
submit_gate olmo-gsm8k allenai/OLMo-2-0425-1B-Instruct gsm8k_strict/v1 1024 512 1536 0
submit_baseline olmo-gsm8k allenai/OLMo-2-0425-1B-Instruct gsm8k_strict/v1 1024 1536 0
submit_gate qwen3-math Qwen/Qwen3-1.7B math_lighteval/v1 1024 1024 2048 1
submit_baseline qwen3-math Qwen/Qwen3-1.7B math_lighteval/v1 1024 2048 1
submit_gate r1-sail deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B sail_math_1460/v2 4096 1024 5120 0
submit_baseline r1-sail deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B sail_math_1460/v2 4096 5120 0

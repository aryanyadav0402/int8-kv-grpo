#!/usr/bin/env bash
#SBATCH --job-name=mismatch-run-arm
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/run-arm-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
CODE_DIR="${RUN_ARM_CODE_DIR:-$BASE/code}"
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
ARM="${ARM:?}"
SEED="${SEED:?}"
TOKEN_BUDGET="${TOKEN_BUDGET:?}"
STEPS="${STEPS:?}"
DATA_DIR="${DATA_DIR:?}"
VAL_DIR="${VAL_DIR:?}"
RUN_TAG="${RUN_TAG:?}"
SAMPLER_CHECK="${SAMPLER_CHECK:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
VAL_ONLY="${VAL_ONLY:-0}"
[[ "$VAL_ONLY" = 0 || "$VAL_ONLY" = 1 ]] || { echo "invalid VAL_ONLY: $VAL_ONLY" >&2; exit 1; }
LR="${LR:-1e-6}"
[[ "$LR" = 1e-6 || "$LR" = 3e-6 ]] || { echo "invalid LR: $LR" >&2; exit 1; }
ROLLOUT_SEED="$SEED"
[[ "$ROLLOUT_SEED" =~ ^[0-9]+$ ]] || { echo "invalid ROLLOUT_SEED: $ROLLOUT_SEED" >&2; exit 1; }
SAVE_MODE="${SAVE_MODE:-hf_model}"
SAVE_EVERY="${SAVE_EVERY:-22}"
[[ "$SAVE_EVERY" = 22 || "$SAVE_EVERY" = 1 ]] || { echo "invalid SAVE_EVERY: $SAVE_EVERY" >&2; exit 1; }
[[ "$SAVE_MODE" = full || "$SAVE_MODE" = hf_model || "$SAVE_MODE" = both || "$SAVE_MODE" = none ]] || { echo "invalid SAVE_MODE: $SAVE_MODE" >&2; exit 1; }
EXPECT_CONFIG_SHA256="${EXPECT_CONFIG_SHA256:-}"
[[ -z "$EXPECT_CONFIG_SHA256" || "$EXPECT_CONFIG_SHA256" =~ ^[0-9a-fA-F]{64}$ ]] || { echo "invalid EXPECT_CONFIG_SHA256: $EXPECT_CONFIG_SHA256" >&2; exit 1; }
MIN_FREE_GB="${MIN_FREE_GB:-}"
[[ -z "$MIN_FREE_GB" || "$MIN_FREE_GB" =~ ^[0-9]+$ ]] || { echo "invalid MIN_FREE_GB: $MIN_FREE_GB" >&2; exit 1; }
MAX_RESPONSE="${MAX_RESPONSE:-2048}"
[[ "$MAX_RESPONSE" = 2048 || "$MAX_RESPONSE" = 4096 ]]
[[ "$ARM" =~ ^(S0C0|S0T0|S1C0|S0C2|S0C3|S2C0|S2C1)$ ]] || { echo "invalid ARM: $ARM" >&2; exit 1; }
[[ "$SEED" =~ ^[0-9]+$ && "$STEPS" =~ ^[0-9]+$ ]]
[[ "$TOKEN_BUDGET" = 8192 || "$TOKEN_BUDGET" = 6144 || "$TOKEN_BUDGET" = 4096 ]]
[[ "$RUN_TAG" =~ ^[a-zA-Z0-9_-]+$ ]]
[[ "$DATA_DIR" = /* && "$VAL_DIR" = /* ]]
[[ "$SAMPLER_CHECK" = 0 || "$SAMPLER_CHECK" = 1 ]]
[[ "$PREFLIGHT_ONLY" = 0 || "$PREFLIGHT_ONLY" = 1 ]]
RUN_NAME="${ARM}-s${SEED}-b${TOKEN_BUDGET}-${RUN_TAG}"
if [[ "$PREFLIGHT_ONLY" = 1 ]]; then
  RUN="${PREFLIGHT_DIR:-$BASE/results/preflight-run-arm-${ARM}}"
  [[ "$RUN" = "$BASE/results/"* && "$RUN" != *"/../"* && "$RUN" != */.. ]]
else
  RUN="$BASE/results/run-arm-${RUN_NAME}-${SLURM_JOB_ID:?}"
fi
CHECKPOINT_DIR="$SCRATCH/ckpt/$RUN_NAME"
ROLLOUT_DIR="$SCRATCH/rollouts/$RUN_NAME"
METRICS_FILE="$RUN/metrics-${SLURM_JOB_ID:?}.jsonl"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$DATA_DIR/train.parquet"
test -f "$VAL_DIR/test.parquet"
test -f "$CODE_DIR/arms.yaml"
if [[ "$PREFLIGHT_ONLY" != 1 && -e "$CHECKPOINT_DIR" ]]; then
  echo "checkpoint folder already exists: $CHECKPOINT_DIR" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != 1 && -e "$ROLLOUT_DIR" ]]; then
  echo "rollout folder already exists: $ROLLOUT_DIR" >&2
  exit 1
fi
FREE_BYTES_AT_START=$("$PY" - "$SCRATCH" "$MIN_FREE_GB" <<'PYFREE'
import os
import sys

stat = os.statvfs(sys.argv[1])
free_bytes = stat.f_bavail * stat.f_frsize
if sys.argv[2] and free_bytes < int(sys.argv[2], 10) * 1000000000:
    print(f"not enough free space: {free_bytes}", file=sys.stderr)
    sys.exit(1)
print(free_bytes)
PYFREE
)
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf" "$SCRATCH/ray"
test -f "$RUN/submission_manifest.json"
date -u +%FT%TZ > "$RUN/start_time.txt"
"$PY" - "$RUN/memstat.tsv" "${SLURM_JOB_ID:?}" <<'PY' &
import datetime
import subprocess
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
job_component = f"job_{sys.argv[2]}"

try:
    version = "v2" if subprocess.check_output(
        ["stat", "-fc", "%T", "/sys/fs/cgroup"], text=True
    ).strip() == "cgroup2fs" else "v1"
    entries = [line.split(":", 2) for line in Path("/proc/self/cgroup").read_text().splitlines()]
    entry = next((parts for parts in entries if version == "v2" and parts[0] == "0"
                  or version == "v1" and "memory" in parts[1].split(",")), None)
    if entry is None:
        raise RuntimeError(f"no {version} memory cgroup entry")
    components = Path(entry[2]).parts
    if job_component not in components:
        raise RuntimeError(f"{job_component} absent from memory cgroup")
    job_path = Path(*components[:components.index(job_component) + 1])
    root = Path("/sys/fs/cgroup") if version == "v2" else Path("/sys/fs/cgroup/memory")
    cgroup = root / str(job_path).lstrip("/")
    usage = cgroup / ("memory.current" if version == "v2" else "memory.usage_in_bytes")
    stats = cgroup / "memory.stat"
    # Check both files before writing the header. Failed reads are logged once below.
    usage.read_text()
    stats.read_text()
    with out.open("w", encoding="utf-8") as stream:
        stream.write(f"# cgroup_version={version}\ttimestamp_utc\ttotal_bytes\tanon_bytes\tfile_bytes\tshmem_bytes\n")
        stream.flush()
        while True:
            values = dict(line.split() for line in stats.read_text().splitlines())
            keys = ("anon", "file", "shmem") if version == "v2" else (
                "total_rss", "total_cache", "total_shmem")
            stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
            stream.write("\t".join([stamp, str(int(usage.read_text().strip())),
                                    *(str(int(values[key])) for key in keys)]) + "\n")
            stream.flush()
            time.sleep(30)
except Exception as exc:
    try:
        with out.open("a", encoding="utf-8") as stream:
            stream.write(f"memstat unavailable: {type(exc).__name__}: {str(exc).replace(chr(10), ' ')}\n")
    except Exception:
        pass
PY
MEMSTAT_PID=$!
trap 'kill "$MEMSTAT_PID" 2>/dev/null || true; wait "$MEMSTAT_PID" 2>/dev/null || true' EXIT
squeue -w "<node>" > "$RUN/queue_start.txt"
if [[ -d "$CHECKPOINT_DIR" ]]; then
  CHECKPOINT_DIR_EXISTED_AT_START=1
else
  CHECKPOINT_DIR_EXISTED_AT_START=0
fi
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" RAY_TMPDIR="$SCRATCH/ray"
export TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0

ARGS=(
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
  data.train_files="$DATA_DIR/train.parquet" data.val_files="$VAL_DIR/test.parquet"
  data.train_batch_size=64 data.max_prompt_length=2048
  data.max_response_length="$MAX_RESPONSE" data.filter_overlong_prompts=true
  data.truncation=error data.dataloader_num_workers=2 data.seed="$SEED"
  actor_rollout_ref.model.path=Qwen/Qwen3-1.7B
  actor_rollout_ref.model.use_remove_padding=true
  actor_rollout_ref.model.enable_gradient_checkpointing=true
  actor_rollout_ref.actor.optim.lr="$LR"
  actor_rollout_ref.actor.data_loader_seed="$SEED"
  actor_rollout_ref.actor.fsdp_config.seed="$SEED"
  actor_rollout_ref.ref.fsdp_config.seed="$SEED"
  critic.data_loader_seed="$SEED" critic.fsdp.seed="$SEED"
  reward.reward_model.rollout.seed="$SEED"
  actor_rollout_ref.actor.ppo_mini_batch_size=64
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.use_kl_loss=false
  actor_rollout_ref.actor.entropy_coeff=0
  actor_rollout_ref.actor.use_dynamic_bsz=true
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$TOKEN_BUDGET"
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  actor_rollout_ref.rollout.name=vllm
  actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.n=8
  actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.top_p=1.0
  actor_rollout_ref.rollout.top_k=-1
  actor_rollout_ref.rollout.calculate_log_probs=true
  actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
  actor_rollout_ref.rollout.enable_prefix_caching=true
  actor_rollout_ref.rollout.max_model_len="$((2048 + MAX_RESPONSE))"
  actor_rollout_ref.rollout.max_num_seqs=160
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5
  actor_rollout_ref.rollout.enforce_eager=false
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.seed="$ROLLOUT_SEED"
  actor_rollout_ref.ref.fsdp_config.param_offload=true
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
  trainer.use_v1=false trainer.nnodes=1 trainer.n_gpus_per_node=1
  'trainer.logger=[console,file]'
  trainer.project_name=mismatch_lab trainer.experiment_name="${RUN_NAME}"
  trainer.total_training_steps="$STEPS" trainer.val_before_train=true
  trainer.test_freq=10 trainer.save_freq="$SAVE_EVERY" trainer.resume_mode=auto
  trainer.max_actor_ckpt_to_keep=2 trainer.default_local_dir="$CHECKPOINT_DIR"
  trainer.rollout_data_dir="$ROLLOUT_DIR"
  ray_kwargs.ray_init.runtime_env.py_executable=null
  +data.apply_chat_template_kwargs.enable_thinking=false
  '++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_FLASHINFER_SAMPLER="0"'
  "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH=$METRICS_FILE"
)
if [[ "$SAMPLER_CHECK" = 1 ]]; then
  ARGS+=('++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO')
fi
mapfile -t ARM_ARGS < <("$PY" - "$CODE_DIR/arms.yaml" "$ARM" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as stream:
    arms = yaml.safe_load(stream)
overrides = arms[sys.argv[2]]
assert isinstance(overrides, list) and overrides
for override in overrides:
    assert isinstance(override, str)
    print(override)
PY
)
test "${#ARM_ARGS[@]}" -gt 0
ARGS+=("${ARM_ARGS[@]}")
if [[ "$VAL_ONLY" = 1 ]]; then
  ARGS+=(trainer.val_only=true trainer.validation_data_dir="$RUN/valdump")
fi
case "$SAVE_MODE" in
  hf_model) ARGS+=('actor_rollout_ref.actor.checkpoint.save_contents=[hf_model]') ;;
  both) ARGS+=('actor_rollout_ref.actor.checkpoint.save_contents=[model,hf_model]') ;;
  none) ARGS+=(trainer.save_freq=-1) ;;
esac
for arg in "${ARGS[@]}"; do
  [[ "$arg" != *val_max_samples* ]] || { echo "val_max_samples override forbidden" >&2; exit 1; }
done
printf '%s\n' "${ARGS[@]}" > "$RUN/overrides.txt"
cd "$VERL"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" --cfg job > "$RUN/resolved_config.yaml" 2> "$RUN/config.err"

# Fail before training if the pinned schema acquires any unaccounted seed key.
"$PY" - "$RUN/resolved_config.yaml" "$SEED" <<'PYSEEDS'
import json
import sys
from pathlib import Path
import yaml
expected = {
    "data.seed", "actor_rollout_ref.rollout.seed",
    "actor_rollout_ref.actor.data_loader_seed", "actor_rollout_ref.actor.fsdp_config.seed",
    "actor_rollout_ref.ref.fsdp_config.seed", "critic.data_loader_seed", "critic.fsdp.seed",
    "reward.reward_model.rollout.seed",
}
found = {}
def walk(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if "seed" in str(key).lower():
                found[path] = item
            walk(item, path)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            walk(item, f"{prefix}.{i}")
walk(yaml.safe_load(Path(sys.argv[1]).read_text()))
unknown = set(found) - expected
missing = expected - set(found)
if unknown or missing:
    raise SystemExit(f"unknown seed key(s): {sorted(unknown)}; missing seed key(s): {sorted(missing)}")
if any(value != int(sys.argv[2]) for value in found.values()):
    raise SystemExit(f"seed values differ from SEED: {found}")
Path(sys.argv[1]).with_name("seed_keys.json").write_text(json.dumps(found, indent=2) + "\n")
PYSEEDS

"$PY" - "$RUN" "$BASE" "$VERL" "$DATA_DIR" "$VAL_DIR" "$ARM" "$SEED" "$TOKEN_BUDGET" "$STEPS" "$RUN_TAG" "$CHECKPOINT_DIR" "$ROLLOUT_DIR" "$METRICS_FILE" "$CHECKPOINT_DIR_EXISTED_AT_START" "$PREFLIGHT_ONLY" "$MAX_RESPONSE" "$VAL_ONLY" "$LR" "$ROLLOUT_SEED" "$SAVE_MODE" "$EXPECT_CONFIG_SHA256" "$FREE_BYTES_AT_START" "$CODE_DIR" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

(run, base, verl, data_dir, val_dir) = map(Path, sys.argv[1:6])
(arm, seed, budget, steps, tag) = sys.argv[6:11]
(checkpoint_dir, rollout_dir, metrics_file) = map(Path, sys.argv[11:14])
checkpoint_existed, preflight = sys.argv[14:16]
max_response = int(sys.argv[16])
val_only = sys.argv[17] == "1"
lr = float(sys.argv[18])
rollout_seed = int(sys.argv[19])
save_mode = sys.argv[20]
expected_config_sha256 = sys.argv[21].lower()
free_bytes_at_start = int(sys.argv[22])
code_dir = Path(sys.argv[23])
config_bytes = (run / "resolved_config.yaml").read_bytes()
config_lines = config_bytes.split(b"\n")
normalised_config = b"".join(line + b"\n" for line in config_lines[:-1]
                             if b"VERL_FILE_LOGGER_PATH" not in line)
if config_lines[-1] and b"VERL_FILE_LOGGER_PATH" not in config_lines[-1]:
    normalised_config += config_lines[-1]
resolved_config_norm_sha256 = hashlib.sha256(normalised_config).hexdigest()
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
submission = json.loads((run / "submission_manifest.json").read_text())
assert submission["project_git_sha_at_submission"]
manifest = dict(submission)
manifest.update({
    "verl_git_sha_shared": subprocess.check_output(
        ["git", "-C", str(base / "verl"), "rev-parse", "HEAD"], text=True).strip(),
    "verl_runtime_path": str(verl),
    "staged_code_sha256_runtime": {
        name: sha((code_dir if name != "tree_hash.py" else base / "code") / name)
        for name in ("run_arm.sh", "arms.yaml", "tree_hash.py")},
    "data_files_sha256_runtime": {
        "train": sha(data_dir / "train.parquet"),
        "val": sha(val_dir / "test.parquet")},
    "arm": arm, "seed": int(seed), "token_budget": int(budget),
    "steps": int(steps), "run_tag": tag,
    "max_response_length": max_response, "max_model_len": 2048 + max_response,
    "overrides": (run / "overrides.txt").read_text().splitlines(),
    "checkpoint_dir": str(checkpoint_dir), "rollout_dir": str(rollout_dir),
    "metrics_file": str(metrics_file),
    "checkpoint_dir_existed_at_start": checkpoint_existed == "1",
    "resume_happened": False if checkpoint_existed == "0" else None,
    "queue_start_sha256": sha(run / "queue_start.txt"),
    "resolved_config_sha256": sha(run / "resolved_config.yaml"),
    "preflight_only": preflight == "1",
    "val_only": val_only,
    "lr": lr,
    "rollout_seed": rollout_seed,
    "save_mode": save_mode,
    "seed_keys": json.loads((run / "seed_keys.json").read_text()),
    "resolved_config_norm_sha256": resolved_config_norm_sha256,
    "free_bytes_at_start": free_bytes_at_start,
    "mem_request": "96G",
    "memstat_file": str(run / "memstat.tsv"),
})
tree_sha, tree_files = subprocess.check_output(
    [str(verl / ".venv/bin/python"), str(base / "code/tree_hash.py"), str(verl / "verl")],
    text=True).split()
manifest["verl_runtime_tree_sha256"] = tree_sha
manifest["verl_runtime_tree_files"] = int(tree_files)
assert manifest["verl_git_sha_shared"] == manifest["verl_git_sha"]
assert manifest["staged_code_sha256_runtime"] == manifest["staged_code_sha256"]
assert manifest["data_files_sha256_runtime"] == {
    "train": manifest["data_files"]["train"]["sha256"],
    "val": manifest["data_files"]["val"]["sha256"]}
(run / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
if expected_config_sha256 and expected_config_sha256 != resolved_config_norm_sha256:
    print(f"config hash mismatch: expected {expected_config_sha256} got {resolved_config_norm_sha256}",
          file=sys.stderr)
    sys.exit(1)
PY

if [[ "$PREFLIGHT_ONLY" = 1 ]]; then
  squeue -w "<node>" > "$RUN/queue_end.txt"
  date -u +%FT%TZ > "$RUN/end_time.txt"
  exit 0
fi

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
"$PY" -m verl.trainer.main_ppo "${ARGS[@]}" > "$RUN/train.log" 2>&1
squeue -w "<node>" > "$RUN/queue_end.txt"
sstat -j "${SLURM_JOB_ID}.batch" -o MaxRSS -P > "$RUN/maxrss.txt"
date -u +%FT%TZ > "$RUN/end_time.txt"
"$PY" - "$RUN" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((run / "manifest.json").read_text())
log = (run / "train.log").read_text(errors="replace")
peaks = [float(value) for value in re.findall(
    r"actor/perf/max_memory_allocated_gb:np.float64\(([-+\d.eE]+)\)", log)]
manifest.update({
    "job_state": "COMPLETED", "exit_code": "0:0",
    "gpu": (run / "gpu.txt").read_text().strip(),
    "peak_gpu_memory_allocated_gb": max(peaks) if peaks else None,
    "maxrss": (run / "maxrss.txt").read_text().strip(),
    "queue_end_sha256": sha(run / "queue_end.txt"),
    "resume_happened": bool(re.search(r"resum(?:ed|ing) from checkpoint", log, re.I)),
    "end_time_utc": (run / "end_time.txt").read_text().strip(),
})
(run / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

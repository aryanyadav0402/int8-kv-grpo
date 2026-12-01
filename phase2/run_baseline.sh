#!/usr/bin/env bash
#SBATCH --job-name=mismatch-baseline
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/home/USER/mismatch-lab/results/baseline-%j.out
set -Eeuo pipefail

BASE=/home/USER/mismatch-lab
SCRATCH=/disk/scratch/USER/mismatch-lab
VERL="$SCRATCH/verl"
PY="$VERL/.venv/bin/python"
BASELINE_ID="${BASELINE_ID:?set a short baseline name}"
MODEL_ID="${MODEL_ID:?set Hugging Face model id}"
DATA_DIR="${DATA_DIR:?set dataset directory}"
MAX_RESPONSE="${MAX_RESPONSE:?set response cap}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:?set context length}"
NO_THINK="${NO_THINK:-0}"
ENGINE_PRESET="${ENGINE_PRESET:-}"
[[ "$ENGINE_PRESET" = "" || "$ENGINE_PRESET" = verl ]] || { echo "invalid ENGINE_PRESET: $ENGINE_PRESET" >&2; exit 1; }
REQUIRE_MODEL_DIR="${REQUIRE_MODEL_DIR:-0}"
WRITE_SCORES="${WRITE_SCORES:-0}"
[[ "$REQUIRE_MODEL_DIR" = 0 || "$REQUIRE_MODEL_DIR" = 1 ]] || { echo "invalid REQUIRE_MODEL_DIR: $REQUIRE_MODEL_DIR" >&2; exit 1; }
[[ "$WRITE_SCORES" = 0 || "$WRITE_SCORES" = 1 ]] || { echo "invalid WRITE_SCORES: $WRITE_SCORES" >&2; exit 1; }
RUN="$BASE/results/baseline-${BASELINE_ID}-${SLURM_JOB_ID:?}"

test "$(hostname -s)" = "<node>"
test -x "$PY"
test -f "$DATA_DIR/train.parquet"
test -f "$DATA_DIR/test.parquet"
if [[ "$WRITE_SCORES" = 1 ]]; then test -f "$BASE/code/scores_by_index.py"; fi
MODEL_FILES_SHA256=""
if [[ "$REQUIRE_MODEL_DIR" = 1 ]]; then
  MODEL_FILES_SHA256=$("$PY" - "$MODEL_ID" <<'PYMODEL'
import hashlib
import json
import sys
from pathlib import Path

model = Path(sys.argv[1])
missing = []
if not model.is_dir():
    missing.append("not a folder: " + str(model))
for name in ("config.json", "generation_config.json"):
    if not (model / name).is_file():
        missing.append("missing " + name)
if not any((model / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "spiece.model")):
    missing.append("missing tokenizer file (tokenizer.json, tokenizer.model or spiece.model)")
single = model / "model.safetensors"
index = model / "model.safetensors.index.json"
shards = sorted(p for p in model.glob("model-*.safetensors") if p.is_file())
if not single.is_file():
    if not index.is_file():
        missing.append("missing model.safetensors or model.safetensors.index.json")
    elif not shards:
        missing.append("missing weight shard (model-*.safetensors)")
if missing:
    for message in missing:
        print(message, file=sys.stderr)
    sys.exit(1)
weights = sorted(p for p in model.glob("*.safetensors") if p.is_file())
hashes = {}
for path in weights + [model / "generation_config.json"]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    hashes[path.name] = digest.hexdigest()
print(json.dumps(hashes, sort_keys=True))
PYMODEL
)
fi
mkdir -p "$RUN" "$SCRATCH/tmp" "$SCRATCH/hf"
export HF_HOME="$SCRATCH/hf" XDG_CACHE_HOME="$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONPATH="$VERL"
export VLLM_USE_FLASHINFER_SAMPLER=0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$RUN/gpu.txt"
date -u +%FT%TZ > "$RUN/start_time.txt"

ARGS=(--model "$MODEL_ID" --train-file "$DATA_DIR/train.parquet"
  --val-file "$DATA_DIR/test.parquet" --max-tokens "$MAX_RESPONSE"
  --max-model-len "$MAX_MODEL_LEN" --out "$RUN")
if [[ -f "$DATA_DIR/dataset_manifest.json" ]]; then
  ARGS+=(--dataset-manifest "$DATA_DIR/dataset_manifest.json")
fi
if [[ "$NO_THINK" = 1 ]]; then ARGS+=(--no-thinking); fi
if [[ "$ENGINE_PRESET" = verl ]]; then
  ARGS+=(--batch-size 500 --max-num-seqs 160 --gpu-memory-utilization 0.5 --no-enforce-eager)
fi
"$PY" "$BASE/code/val_baseline.py" "${ARGS[@]}" > "$RUN/run.log" 2>&1
date -u +%FT%TZ > "$RUN/end_time.txt"
"$PY" - "$RUN" "$MODEL_FILES_SHA256" <<'PY'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
path = run / 'manifest.json'
data = json.loads(path.read_text())
if sys.argv[2]:
    data['model_files_sha256'] = json.loads(sys.argv[2])
data['gpu'] = (run / 'gpu.txt').read_text().strip()
data['start_time_utc'] = (run / 'start_time.txt').read_text().strip()
data['end_time_utc'] = (run / 'end_time.txt').read_text().strip()
path.write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps({key: data[key] for key in ('model', 'count', 'accuracy', 'response_length/clip_ratio', 'generation_seconds')}, indent=2))
PY
if [[ "$WRITE_SCORES" = 1 ]]; then
  "$PY" "$BASE/code/scores_by_index.py" --in "$RUN/predictions.jsonl" --out "$RUN/scores.tsv" > "$RUN/scores.log" 2>&1
fi

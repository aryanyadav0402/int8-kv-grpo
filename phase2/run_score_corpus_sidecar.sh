#!/usr/bin/env bash
#SBATCH --job-name=tk57-corpus
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --nodelist=<node>
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/USER/mismatch-lab/results/tk57-%j.out
# TK-57, the v3 models: read EXPECTED_WEIGHTS at run time from the sidecar that the copy step wrote and verified,
# then run the staged wrapper run_score_corpus.sh, unchanged, in this allocation. The checkpoints of runs 2 to 12
# do not exist when their scoring jobs are submitted, so their weight hashes can only be read once their block has
# copied them (the decision log, TK-57 step 4, 21 Nov 2026). The scorer still hashes the weight files and refuses
# a mismatch.
# Export the wrapper's variables (NAME, SCORER, EXPECTED_SCRIPT_SHA, PROJECT_GIT_SHA, CHECKS, OWN_PROBE or
# NO_OWN_PROBE, OWN_PROBE_NOTE; see run_score_corpus.sh), never EXPECTED_WEIGHTS, plus
#   WRAPPER_SHA   SHA-256 of the staged run_score_corpus.sh
#   PARSER_SHA    SHA-256 of the staged sidecar_weights.py
#   LAUNCHER_SHA  SHA-256 of this script as submitted
# then submit with
#     sbatch --export=ALL [--time=...] [--nice=...] [--dependency=...] code/tk57/run_score_corpus_sidecar.sh
# It also checks every file of the model folder against the sidecar (sha256sum -c). On any mismatch the job stops
# here, before the wrapper makes its run folder.
set -Eeuo pipefail
BASE=/home/USER/mismatch-lab
PY=/disk/scratch/USER/mismatch-lab/verl/.venv/bin/python
WRAPPER="$BASE/code/tk57/run_score_corpus.sh"
PARSER="$BASE/code/tk57/sidecar_weights.py"
SCORER="${SCORER:?}"
WRAPPER_SHA="${WRAPPER_SHA:?}"
PARSER_SHA="${PARSER_SHA:?}"
LAUNCHER_SHA="${LAUNCHER_SHA:?}"
[[ -z "${EXPECTED_WEIGHTS:-}" ]] || { echo "EXPECTED_WEIGHTS comes from the sidecar here, not the environment" >&2; exit 1; }
[[ "$SCORER" = *=/* ]] || { echo "SCORER must be NAME=/absolute/model/folder" >&2; exit 1; }
SELF_SHA="$(sha256sum "$0" | cut -d' ' -f1)"
echo "launcher_sha256 $SELF_SHA"
[[ "$SELF_SHA" = "$LAUNCHER_SHA" ]] || { echo "launcher SHA-256 mismatch: $SELF_SHA" >&2; exit 1; }
[[ "$(sha256sum "$WRAPPER" | cut -d' ' -f1)" = "$WRAPPER_SHA" ]] || { echo "wrapper SHA-256 mismatch: $WRAPPER" >&2; exit 1; }
[[ "$(sha256sum "$PARSER" | cut -d' ' -f1)" = "$PARSER_SHA" ]] || { echo "parser SHA-256 mismatch: $PARSER" >&2; exit 1; }
MODEL_DIR="${SCORER#*=}"
sha256sum -c --quiet --strict "$MODEL_DIR.sha256" || { echo "the model folder differs from its sidecar: $MODEL_DIR" >&2; exit 1; }
EXPECTED_WEIGHTS="$("$PY" -I "$PARSER" "$MODEL_DIR")"
export EXPECTED_WEIGHTS
echo "EXPECTED_WEIGHTS from $MODEL_DIR.sha256: $EXPECTED_WEIGHTS"
exec bash "$WRAPPER"

#!/usr/bin/env bash
# TK-57 step 4: submit the v3 scoring jobs and the descriptive scorings (the decision log, "TK-57 step 4",
# 21 Nov 2026). Run on the head node from the staged copy, with PROJECT_GIT_SHA, PARSER_SHA and LAUNCHER_SHA exported:
#     bash code/tk57/submit_tk57_step4.sh dry      check the IDs, print every job, sbatch --test-only; submits nothing
#     bash code/tk57/submit_tk57_step4.sh canary   run 1's step-44 job only
#     CANARY_JOB=<id> bash code/tk57/submit_tk57_step4.sh rest   the other 27, once the canary's G2 has passed
# Order and dependencies. Why: this cluster weighs age at 100000 over 14 days (about 300 a hour), so any job of ours
# that waits while eligible outranks a block the moment that block becomes eligible, and could take the resources
# its predecessor frees. So nothing of ours may be waiting, eligible, when a block ends:
#   - one chain, each job afterany on the one before, so only its head is ever eligible:
#     c11-s44 (canary) > c11-s22 > desc-untrained > desc-tk51-C1 > b11-s44 > a11-s44 > at11-s44 > b11-s22 > a11-s22
#     > at11-s22. Block 1's step-44 jobs also wait afterok on block 1 and their F8 job, and after block 2 has started;
#     each step-22 job also waits afterok on its own step-44 job.
#   - block 2's models: step 44 afterok on block 2 and its F8 job, and after block 3 has started; step 22 afterok on
#     step 44. Block 3 is the last block, so nothing after its start needs a chain.
#   - block 3's models: step 44 afterok on block 3 and its F8 job; step 22 afterok on step 44.
#   - desc-tk51-C2 and desc-tk51-C3: afterany on all twelve step-44 jobs.
# Every job has --kill-on-invalid-dep=yes: a dependency that can never be met cancels the job, so the chain goes on.
# Every submission is appended to code/tk57/submissions/step4-2026-11-21.jsonl as it happens.
set -Eeuo pipefail
shopt -s inherit_errexit  # a failed command inside $(...) must stop the script
BASE=/home/USER/mismatch-lab
T="$BASE/code/tk57"
MODE="${1:?usage: submit_tk57_step4.sh dry|canary|rest}"
[[ "$MODE" = dry || "$MODE" = canary || "$MODE" = rest ]]
export EXPECTED_SCRIPT_SHA=29754b2e07203eb1dbb561aba34081d00030e639669de668a967931884c8234f
export WRAPPER_SHA=a0bbc7d43d9de449873bcc3a0a6bbcba52aa72080187b79cbc0b9929270a2676
export PARSER_SHA="${PARSER_SHA:?}" LAUNCHER_SHA="${LAUNCHER_SHA:?}" PROJECT_GIT_SHA="${PROJECT_GIT_SHA:?}"
[[ "$PROJECT_GIT_SHA" =~ ^[0-9a-f]{40}$ && "$PARSER_SHA" =~ ^[0-9a-f]{64}$ && "$LAUNCHER_SHA" =~ ^[0-9a-f]{64}$ ]]
unset EXPECTED_WEIGHTS OWN_PROBE NO_OWN_PROBE OWN_PROBE_NOTE CORPUS_SMOKE NAME SCORER CHECKS
staged() { [[ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ]] || { echo "staged SHA-256 mismatch: $1" >&2; exit 1; }; }
staged "$T/score_fixed_text.py" "$EXPECTED_SCRIPT_SHA"
staged "$T/run_score_corpus.sh" "$WRAPPER_SHA"
staged "$T/sidecar_weights.py" "$PARSER_SHA"
staged "$T/run_score_corpus_sidecar.sh" "$LAUNCHER_SHA"
REC="$T/submissions/step4-2026-11-21.jsonl"
B1=3743529 B2=3743530 B3=3743531

# arm code, letter, seed, block job ("-" for run 1, trained on 28 Oct), F8 job; D25's order of runs
RUNS="S2C1 c 11 - 3690751
S2C0 b 11 $B1 3691651
S0C0 a 11 $B1 3691656
S0T0 at 11 $B1 3691661
S2C1 c 12 $B2 3691666
S0C0 a 12 $B2 3691671
S2C0 b 12 $B2 3691676
S0T0 at 12 $B2 3691681
S0T0 at 13 $B3 3691686
S2C0 b 13 $B3 3691691
S0C0 a 13 $B3 3691696
S2C1 c 13 $B3 3691701"

# Descriptive scorings (D24's same-path ratios): scorer name | folder | weights as the scorer's WEIGHTS records |
# own int8 probe for G2 (the scorer's PROBES)
SNAPSHOT=/disk/scratch/USER/mismatch-lab/hf/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
DESC="untrained|$SNAPSHOT|{\"model-00001-of-00002.safetensors\": \"169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5\", \"model-00002-of-00002.safetensors\": \"912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9\"}|p1h-sail-int8kv-3673897
tk51-C1|$BASE/models/tk51-C1|{\"model.safetensors\": \"dc5eac1757c5db0b681538ca8ecc72f9fa4de24a0c368dcf66762dc69d2ad4c4\"}|p1t-c1-int8kv-3688066
tk51-C2|$BASE/models/tk51-C2|{\"model.safetensors\": \"60e176509f4e8ad0f69c97843d46a9b6e5278b261f2b94d8800e968bd689750a\"}|p1t-c2-int8kv-3688084
tk51-C3|$BASE/models/tk51-C3|{\"model.safetensors\": \"1c27b0e44d7b959105946a04709717ee0b8323b1f1df42d316cc3f76278b1194\"}|p1t-c3-int8kv-3688102"

job_name() {  # from the queue, or from accounting once the job has left it
  local n
  n="$(squeue -h -j "$1" -o %j 2>/dev/null || true)"
  [[ -n "$n" ]] || n="$(sacct -n -X -j "$1" -o JobName%40 2>/dev/null | awk 'NR == 1 {print $1}')"
  echo "$n"
}

check_ids() {  # every block and F8 job under its expected name; F8 jobs still pending wait afterok on their block
  local arm letter seed block f8 dep
  [[ "$(job_name $B1)" = tk56-block1 && "$(job_name $B2)" = tk56-block2 && "$(job_name $B3)" = tk56-block3 ]] ||
    { echo "a block job ID does not carry its name" >&2; exit 1; }
  while read -r arm letter seed block f8; do
    [[ "$(job_name "$f8")" = "tk56-$letter-s$seed-f8" ]] || { echo "job $f8 is not tk56-$letter-s$seed-f8" >&2; exit 1; }
    [[ "$block" = - ]] && continue
    dep="$(squeue -h -j "$f8" -o %E 2>/dev/null || true)"
    [[ -z "$dep" || "$dep" = "(null)" || "$dep" = "afterok:$block(unfulfilled)" ]] ||
      { echo "F8 job $f8 waits on '$dep', not afterok:$block" >&2; exit 1; }
  done <<< "$RUNS"
  echo "IDS_OK 3 blocks, 12 F8 jobs" >&2
}

record() {  # role, job id, script, sbatch arguments...
  local role="$1" id="$2" script="$3"; shift 3
  python3 - "$REC" "$role" "$id" "$script" "$@" <<'PY'
import datetime, json, os, sys
rec, role, job, script, *args = sys.argv[1:]
keys = ('NAME', 'SCORER', 'EXPECTED_WEIGHTS', 'EXPECTED_SCRIPT_SHA', 'PROJECT_GIT_SHA', 'CHECKS', 'OWN_PROBE',
        'NO_OWN_PROBE', 'OWN_PROBE_NOTE', 'WRAPPER_SHA', 'PARSER_SHA', 'LAUNCHER_SHA')
row = dict(job_id=job, role=role, script=script, sbatch_args=args,
           environment={k: os.environ[k] for k in keys if k in os.environ},
           decision="the decision log, 'TK-57 step 4' (21 Nov 2026)",
           submitted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
with open(rec, 'a') as stream:
    stream.write(json.dumps(row) + '\n')
print('RECORDED %s %s %s' % (job, role, ' '.join(args)))
PY
}

sub() {  # role, script, nice, time, dependency ("" for none); the environment is already exported; prints the job ID
  local role="$1" script="$2" nice="$3" time="$4" dep="$5" out
  local args=(--job-name="tk57-$role" --time="$time" --nice="$nice" --kill-on-invalid-dep=yes)
  [[ -z "$dep" ]] || args+=(--dependency="$dep")
  if [[ "$MODE" = dry ]]; then
    printf 'DRY %-15s %s | NAME=%s SCORER=%s CHECKS=%s OWN_PROBE=%s\n' \
      "$role" "${args[*]}" "$NAME" "$SCORER" "$CHECKS" "${OWN_PROBE:-}" >&2
    echo "DRY_$role"
    return
  fi
  out="$(sbatch --export=ALL --parsable "${args[@]}" "$script" < /dev/null)" || { echo "sbatch failed: $role" >&2; exit 1; }
  out="${out%%;*}"
  [[ "$out" =~ ^[0-9]+$ ]] || { echo "sbatch gave no job ID for $role: $out" >&2; exit 1; }
  echo "SUBMITTED $out $role" >&2
  record "$role" "$out" "$script" "${args[@]}" >&2
  echo "$out"
}

v3() {  # arm, seed, step, role, nice, time, dependency[, F8 job for step 44]
  local arm="$1" seed="$2" step="$3" role="$4" nice="$5" time="$6" dep="$7" f8="${8:-}" lc
  lc="$(tr '[:upper:]' '[:lower:]' <<< "$arm")"
  export NAME="v3-$arm-s$seed-step$step" NO_OWN_PROBE=0
  export SCORER="$NAME=$BASE/models/$NAME"
  if [[ "$step" = 44 ]]; then
    [[ "$f8" =~ ^[0-9]+$ ]]
    export CHECKS=v123 OWN_PROBE="$BASE/results/phase1/p1v3-$lc-s$seed-int8kv-$f8" OWN_PROBE_NOTE="own int8 (F8) probe, job $f8"
  else
    export CHECKS=none OWN_PROBE= OWN_PROBE_NOTE="step 22: main scoring only (TK-57)"
  fi
  sub "$role" "$T/run_score_corpus_sidecar.sh" "$nice" "$time" "$dep"
}

desc() {  # line of DESC (1 to 4), dependency
  local name folder weights probe
  IFS='|' read -r name folder weights probe <<< "$(sed -n "${1}p" <<< "$DESC")"
  export NAME="desc-$name" SCORER="$name=$folder" EXPECTED_WEIGHTS="$weights" CHECKS=v123 NO_OWN_PROBE=0
  export OWN_PROBE="$BASE/results/phase1/$probe" OWN_PROBE_NOTE="own int8 probe $probe (descriptive, D24)"
  sub "desc-$name" "$T/run_score_corpus.sh" 1000 10:00:00 "$2"
}

check_ids
if [[ "$MODE" = canary ]]; then
  [[ ! -e "$REC" ]] || { echo "already submitted: $REC exists" >&2; exit 1; }
  P="$BASE/results/phase1/p1v3-s2c1-s11-int8kv-3690751"
  for f in "$BASE/models/v3-S2C1-s11-step44.sha256" "$BASE/models/v3-S2C1-s11-step22.sha256" \
           "$P/scored/config.json" "$P/scored/scored.parquet" "$P/analysis/summary.json"; do
    test -s "$f" || { echo "missing: $f" >&2; exit 1; }
  done
  (v3 S2C1 11 44 c11-s44 0 10:00:00 "" 3690751) > /dev/null
  exit 0
fi
if [[ "$MODE" = rest ]]; then
  [[ "$(wc -l < "$REC")" -eq 1 ]] || { echo "$REC must hold only the canary's line" >&2; exit 1; }
  C11="${CANARY_JOB:?}"
  [[ "$C11" =~ ^[0-9]+$ && "$(job_name "$C11")" = tk57-c11-s44 ]] || { echo "CANARY_JOB is not tk57-c11-s44" >&2; exit 1; }
else
  C11="$(v3 S2C1 11 44 c11-s44 0 10:00:00 "" 3690751)"
fi

# The chain: everything that can run before block 3 starts.
C11_22="$(v3 S2C1 11 22 c11-s22 100 04:00:00 "afterok:$C11")"
D1="$(desc 1 "afterany:$C11_22")"
D2="$(desc 2 "afterany:$D1")"
B11="$(v3 S2C0 11 44 b11-s44 0 10:00:00 "afterok:$B1:3691651,after:$B2,afterany:$D2" 3691651)"
A11="$(v3 S0C0 11 44 a11-s44 0 10:00:00 "afterok:$B1:3691656,after:$B2,afterany:$B11" 3691656)"
AT11="$(v3 S0T0 11 44 at11-s44 0 10:00:00 "afterok:$B1:3691661,after:$B2,afterany:$A11" 3691661)"
B11_22="$(v3 S2C0 11 22 b11-s22 100 04:00:00 "afterok:$B11,afterany:$AT11")"
A11_22="$(v3 S0C0 11 22 a11-s22 100 04:00:00 "afterok:$A11,afterany:$B11_22")"
(v3 S0T0 11 22 at11-s22 100 04:00:00 "afterok:$AT11,afterany:$A11_22") > /dev/null
S44=("$C11" "$B11" "$A11" "$AT11")

# Blocks 2 and 3.
while read -r arm letter seed block f8; do
  [[ "$block" = "$B2" || "$block" = "$B3" ]] || continue
  dep="afterok:$block:$f8"
  [[ "$block" != "$B2" ]] || dep="$dep,after:$B3"
  id="$(v3 "$arm" "$seed" 44 "$letter$seed-s44" 0 10:00:00 "$dep" "$f8")"
  S44+=("$id")
  (v3 "$arm" "$seed" 22 "$letter$seed-s22" 100 04:00:00 "afterok:$id") > /dev/null
done <<< "$RUNS"
[[ "${#S44[@]}" -eq 12 ]]

# The other two descriptive scorings, after every step-44 job.
ALL44="$(IFS=:; echo "${S44[*]}")"
(desc 3 "afterany:$ALL44") > /dev/null
(desc 4 "afterany:$ALL44") > /dev/null

if [[ "$MODE" = dry ]]; then
  echo "--- sbatch --test-only (nothing submitted)" >&2
  (export NAME=v3-S2C0-s11-step44 SCORER="v3-S2C0-s11-step44=$BASE/models/v3-S2C0-s11-step44" CHECKS=v123 \
     OWN_PROBE="$BASE/results/phase1/p1v3-s2c0-s11-int8kv-3691651" OWN_PROBE_NOTE=dry NO_OWN_PROBE=0
   sbatch --test-only --export=ALL --time=10:00:00 --nice=0 --kill-on-invalid-dep=yes \
     --dependency="afterok:$B1:3691651,after:$B2" "$T/run_score_corpus_sidecar.sh" < /dev/null 2>&1 | tail -1)
  (IFS='|' read -r name folder weights probe <<< "$(sed -n 1p <<< "$DESC")"
   export NAME="desc-$name" SCORER="$name=$folder" EXPECTED_WEIGHTS="$weights" CHECKS=v123 NO_OWN_PROBE=0 \
     OWN_PROBE="$BASE/results/phase1/$probe" OWN_PROBE_NOTE=dry
   sbatch --test-only --export=ALL --time=10:00:00 --nice=1000 --kill-on-invalid-dep=yes \
     "$T/run_score_corpus.sh" < /dev/null 2>&1 | tail -1)
fi

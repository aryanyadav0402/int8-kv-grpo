#!/bin/bash
# v3's confirmatory reading (D25 as amended on 28 Oct), run once on the Mac, from main.
# 1. tools/build_tk56_manifest --require-complete on the head node (piped on stdin), into a new folder in its /tmp;
# 2. the manifest copied into notes/readings_v2/ and its SHA-256 compared on both sides;
# 3. notes/readings_v2/read_tk56.py (pinned b01ca08c...) piped to the head node's python3 with that manifest.
# Refuses if any output exists already (results are append-only) or if a pin differs. Writes into notes/readings_v2/:
#   tk56_reruns.json (must exist), build_tk56_manifest_output.txt, tk56_manifest.json, read_tk56_output.txt
# and prints each step's exit status and each file's SHA-256 at the end.
set -u
REPO=~/Projects/mismatch-lab
N=$REPO/notes/readings_v2
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 <login-host>"
PIN_READ=b01ca08c218f059bb0fa3be25a3143ddad871b0d65ae79f6ded55f6bf8586d0f
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
W=/tmp/USER-tk56-reading-$STAMP

for f in "$N/build_tk56_manifest_output.txt" "$N/tk56_manifest.json" "$N/read_tk56_output.txt"; do
  [ -e "$f" ] && { echo "REFUSED: $f exists already (append-only); nothing run"; exit 2; }
done
[ -f "$N/tk56_reruns.json" ] || { echo "REFUSED: $N/tk56_reruns.json missing"; exit 2; }
got=$(shasum -a 256 "$N/read_tk56.py" | cut -d' ' -f1)
[ "$got" = "$PIN_READ" ] || { echo "REFUSED: read_tk56.py is $got, not its pin"; exit 2; }
echo "start $(date '+%Y-%m-%d %H:%M:%S %Z'); repo at $(git -C $REPO rev-parse HEAD); head-node folder $W"
echo "read_tk56.py $got (pin ok); build_tk56_manifest $(shasum -a 256 $REPO/tools/build_tk56_manifest | cut -d' ' -f1)"

$SSH "mkdir -m 700 $W && cat > $W/reruns.json && python3 --version" < "$N/tk56_reruns.json" || { echo "FAILED: could not make $W"; exit 3; }

echo "== manifest $(date '+%H:%M:%S')"
$SSH "python3 -I - --base /home/USER/mismatch-lab --reruns $W/reruns.json --out $W/manifest.json --require-complete" \
  < "$REPO/tools/build_tk56_manifest" > "$N/build_tk56_manifest_output.txt" 2>&1
b=$?
echo "build_tk56_manifest exit $b"
[ "$b" -eq 0 ] || { echo "STOPPED: the builder refused; see $N/build_tk56_manifest_output.txt. Nothing read."; exit 4; }

remote=$($SSH "sha256sum $W/manifest.json" | cut -d' ' -f1)
$SSH "cat $W/manifest.json" > "$N/tk56_manifest.json"
local_sha=$(shasum -a 256 "$N/tk56_manifest.json" | cut -d' ' -f1)
echo "manifest sha256: head node $remote, Mac $local_sha"
[ -n "$remote" ] && [ "$remote" = "$local_sha" ] || { echo "STOPPED: the manifest's copies differ. Nothing read."; exit 5; }

echo "== reading $(date '+%H:%M:%S')"
$SSH "cd $W && python3 -I - $W/manifest.json" < "$N/read_tk56.py" > "$N/read_tk56_output.txt" 2>&1
r=$?
echo "read_tk56 exit $r; end $(date '+%Y-%m-%d %H:%M:%S %Z')"
for f in tk56_reruns.json build_tk56_manifest_output.txt tk56_manifest.json read_tk56_output.txt; do
  printf '%s  %s lines  %s\n' "$(shasum -a 256 $N/$f | cut -d' ' -f1)" "$(wc -l < $N/$f | tr -d ' ')" "$f"
done
exit $r

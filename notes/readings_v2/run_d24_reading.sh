#!/bin/bash
# D24's same-path reading (a description, folded into TK-57), run once on the Mac, from main, after the four
# descriptive scoring jobs (desc-untrained 3743877, desc-tk51-C1 3743878, C2 3743901, C3 3743902) passed their checks.
# read_d24_same_path.py imports the confirmatory gate from read_tk56.py beside it, so it is not piped: both frozen scripts
# are copied into a new folder in the head node's /tmp, each checked there against its pin, and run from that folder.
# Refuses if the output exists already (results are append-only) or if a pin differs. Reads notes/readings_v2/
# d24_manifest.json and writes notes/readings_v2/read_d24_same_path_output.txt.
set -u
REPO=~/Projects/mismatch-lab
N=$REPO/notes/readings_v2
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 <login-host>"
PIN_TK56=b01ca08c218f059bb0fa3be25a3143ddad871b0d65ae79f6ded55f6bf8586d0f
PIN_D24=51d7d1e54d499ad585cddf20bcc0e77640a8ffa4c381f210fb8948e860861a83
OUT=$N/read_d24_same_path_output.txt
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
W=/tmp/USER-d24-reading-$STAMP

[ -e "$OUT" ] && { echo "REFUSED: $OUT exists already (append-only); nothing run"; exit 2; }
[ -f "$N/d24_manifest.json" ] || { echo "REFUSED: $N/d24_manifest.json missing"; exit 2; }
for pair in "read_tk56.py:$PIN_TK56" "read_d24_same_path.py:$PIN_D24"; do
  f=${pair%%:*}; want=${pair#*:}
  got=$(shasum -a 256 "$N/$f" | cut -d' ' -f1)
  [ "$got" = "$want" ] || { echo "REFUSED: $f is $got here, not its pin"; exit 2; }
done
echo "start $(date '+%Y-%m-%d %H:%M:%S %Z'); repo at $(git -C $REPO rev-parse HEAD); head-node folder $W"

$SSH "mkdir -m 700 $W" || { echo "FAILED: could not make $W"; exit 3; }
$SSH "cat > $W/read_tk56.py" < "$N/read_tk56.py"
$SSH "cat > $W/read_d24_same_path.py" < "$N/read_d24_same_path.py"
$SSH "cat > $W/manifest.json" < "$N/d24_manifest.json"
remote=$($SSH "cd $W && sha256sum read_tk56.py read_d24_same_path.py manifest.json")
echo "$remote"
echo "$remote" | grep -q "^$PIN_TK56  read_tk56.py$" && echo "$remote" | grep -q "^$PIN_D24  read_d24_same_path.py$" \
  || { echo "STOPPED: a script's copy on the head node differs from its pin. Nothing read."; exit 5; }
[ "$(echo "$remote" | awk '$2 == "manifest.json" {print $1}')" = "$(shasum -a 256 "$N/d24_manifest.json" | cut -d' ' -f1)" ] \
  || { echo "STOPPED: the manifest's copies differ. Nothing read."; exit 5; }

echo "== reading $(date '+%H:%M:%S')"
$SSH "cd $W && python3 -I read_d24_same_path.py manifest.json" > "$OUT" 2>&1
r=$?
echo "read_d24_same_path exit $r; end $(date '+%Y-%m-%d %H:%M:%S %Z')"
for f in d24_manifest.json read_d24_same_path_output.txt; do
  printf '%s  %s lines  %s\n' "$(shasum -a 256 $N/$f | cut -d' ' -f1)" "$(wc -l < $N/$f | tr -d ' ')" "$f"
done
exit $r

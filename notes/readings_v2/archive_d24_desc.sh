#!/bin/bash
# Archive D24's four descriptive scoring folders (TK-57: desc-untrained 3743877, desc-tk51-C1 3743878, C2 3743901,
# C3 3743902) the way tools/archive_run archives a v3 run's scoring folders (the decision log, 23 Nov amendment):
#   1. refuse unless all four jobs are COMPLETED 0:0 and the folders hold no symlink or special file;
#   2. copy each folder WITHOUT its .parquet files (corpus.json lists each with its SHA-256), plus its job log, with
#      rsync -a -r --ignore-existing from a plain list of names, into ~/Projects/mismatch-lab-results/tk57/d24-desc/,
#      keeping the cluster's layout under results/;
#   3. hash every copied file on both sides, sorted as LC_ALL=C sorts; refuse on any difference; write the list in
#      sha256sum format, paths relative to BASE, to ~/Projects/mismatch-lab-results/tk57/d24-desc.sha256;
#   4. only if 3 passed: under the cluster lock (flock -n), chmod -R a-w on the four folders (parquet files included)
#      and the four logs; then find must report no path with a write bit.
# It prints names, counts, sizes and digests only, never a file's content. Usage: bash archive_d24_desc.sh [--dry-run]
set -u
BASE=/home/USER/mismatch-lab
DEST=$HOME/Projects/mismatch-lab-results/tk57/d24-desc
LIST=$HOME/Projects/mismatch-lab-results/tk57/d24-desc.sha256
SSH="ssh -o BatchMode=yes -o ConnectTimeout=30 <login-host>"
JOBS="3743877 3743878 3743901 3743902"
FOLDERS="results/tk57-desc-untrained-3743877 results/tk57-desc-tk51-C1-3743878 results/tk57-desc-tk51-C2-3743901 results/tk57-desc-tk51-C3-3743902"
LOGS="results/tk57-3743877.out results/tk57-3743878.out results/tk57-3743901.out results/tk57-3743902.out"
DRY=0; [ "${1:-}" = "--dry-run" ] && DRY=1
T=$(mktemp -d "${TMPDIR:-/tmp}/archive_d24.XXXXXX")

echo "start $(date '+%Y-%m-%d %H:%M:%S %Z')"
# 1. states, and no symlink or special file
states=$($SSH "sacct -X -n -P -j ${JOBS// /,} -o JobID,State,ExitCode")
echo "$states"
n_ok=$(echo "$states" | awk -F'|' '$2 == "COMPLETED" && $3 == "0:0"' | wc -l | tr -d ' ')
[ "$n_ok" = 4 ] || { echo "REFUSED: not all four jobs are COMPLETED 0:0"; exit 1; }
odd=$($SSH "cd $BASE && find $FOLDERS $LOGS ! -type f ! -type d | wc -l")
[ "$odd" = 0 ] || { echo "REFUSED: $odd symlinks or special files"; exit 1; }

# the plain list of names: every file of the four folders that is not a .parquet file, and the four logs
$SSH "cd $BASE && { find $FOLDERS -type f ! -name '*.parquet'; for f in $LOGS; do echo \$f; done; } | LC_ALL=C sort" > "$T/names"
n=$(wc -l < "$T/names" | tr -d ' ')
kept=$($SSH "cd $BASE && find $FOLDERS -type f -name '*.parquet' -printf '%s\n' | awk '{n++; s+=\$1} END {print n, s}'")
echo "to copy: $n files (the four folders without .parquet files, and the four logs); .parquet files that stay on the cluster: $kept (count, bytes)"
[ "$DRY" = 1 ] && { echo "dry run: nothing copied or changed"; head -3 "$T/names"; exit 0; }

# 2. copy
mkdir -p "$DEST"
rsync -a -r --ignore-existing --files-from="$T/names" -e "ssh -o BatchMode=yes -o ConnectTimeout=30" "<login-host>:"$BASE/ "$DEST/" \
  || { echo "FAILED: rsync"; exit 4; }

# 3. hash both sides with the same list and order
$SSH "cd $BASE && LC_ALL=C sort | while IFS= read -r f; do sha256sum \"\$f\"; done" < "$T/names" > "$T/remote.sha256"
( cd "$DEST" && LC_ALL=C sort "$T/names" | while IFS= read -r f; do shasum -a 256 "$f"; done ) > "$T/local.sha256"
nr=$(wc -l < "$T/remote.sha256" | tr -d ' '); nl=$(wc -l < "$T/local.sha256" | tr -d ' ')
extra=$(cd "$DEST" && find . -type f ! -name '*.parquet' | sed 's|^\./||' | LC_ALL=C sort | LC_ALL=C comm -23 - "$T/names" | wc -l | tr -d ' ')
if [ "$nr" = "$n" ] && [ "$nl" = "$n" ] && cmp -s "$T/remote.sha256" "$T/local.sha256" && [ "$extra" = 0 ]; then
  cp "$T/local.sha256" "$LIST.tmp" && mv "$LIST.tmp" "$LIST"
  echo "hashes: $n of $n equal on both sides; extra files on the Mac: 0; list $LIST ($(shasum -a 256 "$LIST" | cut -c1-8)…)"
else
  echo "REFUSED: remote $nr, local $nl of $n hashed; extra on the Mac $extra"; diff "$T/remote.sha256" "$T/local.sha256" | cut -c1-120 | head; exit 1
fi

# 4. read-only, under the cluster lock
ro=$($SSH "cd $BASE && flock -n $BASE/.cluster.lock -c 'date +%H:%M:%S; chmod -R a-w $FOLDERS $LOGS; echo chmod \$?; date +%H:%M:%S' 2>&1 || echo 'LOCK HELD or flock failed'; find $FOLDERS $LOGS \\( -perm -200 -o -perm -020 -o -perm -002 \\) | wc -l")
echo "$ro"
w=$(echo "$ro" | tail -1)
[ "$w" = 0 ] && echo "read-only: the four folders and four logs; no path is writable afterwards" || { echo "REFUSED: $w writable paths"; exit 1; }
echo "end $(date '+%Y-%m-%d %H:%M:%S %Z')"

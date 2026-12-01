#!/usr/bin/env bash
# Run only inside an allocated ICF compute job. Usage: build | stage
set -Eeuo pipefail

ACTION="${1:?usage: stage_runtime.sh build|stage}"
BASE=/home/USER/mismatch-lab
ARCHIVE_DIR="$BASE/archives"
ARCHIVE="$ARCHIVE_DIR/verl-6093e007.tar.gz"
HASH_FILE="$ARCHIVE.sha256"
SCRATCH=/disk/scratch/USER/mismatch-lab
TARGET="$SCRATCH/verl"
MARKER="$TARGET/.archive.sha256"

if [[ "$(hostname -s)" = "<login-host>" ]]; then
    echo 'Runtime archive operations must run on an allocated compute node.' >&2
    exit 2
fi

case "$ACTION" in
    build)
        mkdir -p "$ARCHIVE_DIR"
        if [[ -s "$ARCHIVE" && -s "$HASH_FILE" ]] &&
           (cd "$ARCHIVE_DIR" && sha256sum -c "$(basename "$HASH_FILE")"); then
            echo "Archive already valid: $ARCHIVE"
            exit 0
        fi
        tmp="$ARCHIVE_DIR/.verl-6093e007-${SLURM_JOB_ID:-$$}.tar.gz"
        trap 'rm -f "$tmp"' EXIT
        start=$SECONDS
        tar -C "$BASE" -cf - verl | gzip -1 > "$tmp"
        test -s "$tmp"
        mv "$tmp" "$ARCHIVE"
        (cd "$ARCHIVE_DIR" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$HASH_FILE")")
        echo "archive_build_seconds=$((SECONDS-start))"
        du -h "$ARCHIVE"
        ;;
    stage)
        test -s "$ARCHIVE"
        test -s "$HASH_FILE"
        mkdir -p "$SCRATCH"
        exec 9>"$SCRATCH/.verl-stage.lock"
        flock 9
        start=$SECONDS
        (cd "$ARCHIVE_DIR" && sha256sum -c "$(basename "$HASH_FILE")")
        archive_hash="$(cut -d ' ' -f 1 "$HASH_FILE")"
        if [[ -x "$TARGET/.venv/bin/python" && -f "$MARKER" &&
              "$(cat "$MARKER")" = "$archive_hash" ]]; then
            echo "archive_stage=cache_hit"
            echo "archive_check_seconds=$((SECONDS-start))"
            exit 0
        fi
        tmp="$SCRATCH/.verl-extract-${SLURM_JOB_ID:-$$}"
        old="$SCRATCH/.verl-old-${SLURM_JOB_ID:-$$}"
        trap 'rm -rf "$tmp"' EXIT
        mkdir -p "$tmp"
        gzip -dc "$ARCHIVE" | tar -xf - -C "$tmp"
        test -x "$tmp/verl/.venv/bin/python"
        printf '%s\n' "$archive_hash" > "$tmp/verl/.archive.sha256"
        if [[ -e "$TARGET" ]]; then mv "$TARGET" "$old"; fi
        mv "$tmp/verl" "$TARGET"
        rmdir "$tmp"
        rm -rf "$old"
        echo "archive_stage=extracted"
        echo "archive_check_and_extract_seconds=$((SECONDS-start))"
        ;;
    *) echo "Unknown action: $ACTION" >&2; exit 2 ;;
esac

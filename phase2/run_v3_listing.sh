#!/usr/bin/env bash
set -u
shopt -s dotglob nullglob
SCRATCH=/disk/scratch/USER/mismatch-lab
SAVED="${MODEL_FOLDER:?}"
[[ "$SAVED" =~ ^/disk/scratch/USER/mismatch-lab/ckpt/(S0C0|S0T0|S2C0|S2C1)-s(11|12|13)-b8192-v3/global_step_44/actor/huggingface$ ]] || exit 1
if [[ "${1:-}" = --validate-paths-only ]]; then printf 'MODEL_PATH_ACCEPTED %s\n' "$SAVED"; exit 0; fi
A1="$SCRATCH/models/A1-lr3e6"
printf '%s\n' '1. Filesystem'
hostname
date
if [ -e "$SCRATCH" ]; then df -h "$SCRATCH"; df -B1 --output=avail "$SCRATCH"; else printf 'missing: %s\n' "$SCRATCH"; fi
printf '%s\n' '2. Direct folders under ckpt, models and rollouts'
for root in "$SCRATCH/ckpt" "$SCRATCH/models" "$SCRATCH/rollouts"; do
  if [ -d "$root" ]; then
    for path in "$root"/*; do if [ -d "$path" ]; then du -sh "$path"; fi; done
  else printf 'missing: %s\n' "$root"; fi
done
printf '%s\n' '3. Saved model, actor parent and checkpoint'
if [ -d "$SAVED" ]; then ls -l "$SAVED"; du -sh "$SAVED"; else printf 'missing: %s\n' "$SAVED"; fi
PARENT="${SAVED%/huggingface}"
if [ -d "$PARENT" ]; then ls -l "$PARENT"; else printf 'missing: %s\n' "$PARENT"; fi
CKPT="${SAVED%/global_step_44/actor/huggingface}"
if [ -d "$CKPT" ]; then du -sh "$CKPT"; else printf 'missing: %s\n' "$CKPT"; fi
printf '%s\n' '4. Saved non-model files and same-named A1 files: SHA-256'
if [ -d "$SAVED" ]; then
  for path in "$SAVED"/*; do
    if [ -f "$path" ] && [ "${path##*/}" != model.safetensors ]; then
      sha256sum "$path"
      reference="$A1/${path##*/}"
      if [ -f "$reference" ]; then sha256sum "$reference"; else printf 'missing: %s\n' "$reference"; fi
    fi
  done
else printf 'missing: %s\n' "$SAVED"; fi
printf '%s\n' '5. Five metadata comparisons; tokenizer config diff and full text'
for name in tokenizer_config.json tokenizer.json chat_template.jinja config.json generation_config.json; do
  left="$SAVED/$name"; right="$A1/$name"
  printf 'cmp: %s %s\n' "$left" "$right"
  if [ -f "$left" ] && [ -f "$right" ]; then cmp "$left" "$right" || :; else
    if [ ! -f "$left" ]; then printf 'missing: %s\n' "$left"; fi
    if [ ! -f "$right" ]; then printf 'missing: %s\n' "$right"; fi
  fi
  if [ "$name" = tokenizer_config.json ]; then
    printf 'diff: %s %s\n' "$left" "$right"
    if [ -f "$left" ] && [ -f "$right" ]; then diff "$left" "$right" || :; fi
    for path in "$left" "$right"; do
      printf 'full text: %s\n' "$path"
      if [ -f "$path" ]; then cat "$path"; else printf 'missing: %s\n' "$path"; fi
    done
  fi
done

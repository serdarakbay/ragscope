#!/usr/bin/env bash
# Run every config matching a glob, one after another; log to cache/logs/.
# Usage: bash scripts/run_configs.sh 'configs/ablations/*/dev/*.yaml'
set -u
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p cache/logs
for cfg in $1; do
  log="cache/logs/$(echo "$cfg" | tr '/' '_').log"
  start=$(date +%s)
  if uv run ragscope eval-retrieval -c "$cfg" > "$log" 2>&1; then status=ok; else status=FAILED; fi
  echo "$status $(( $(date +%s) - start ))s $cfg :: $(tail -1 "$log")"
done

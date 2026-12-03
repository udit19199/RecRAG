#!/bin/sh
# Rebuild HippoRAG when the machine is quiet; the cache keeps the 1,940 chunks that worked.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
LOG=runs/musique990/logs/chain_hipporag.log
while pgrep -f 'run_cells.py retrieve-agent' > /dev/null 2>&1; do sleep 60; done
for attempt in 1 2 3; do
  echo "$(date -u +%FT%TZ) hipporag attempt $attempt" >> "$LOG"
  PYTHONPATH=. .venv-hipporag/bin/python runs/musique990/scripts/build_other.py hipporag \
    >> runs/musique990/logs/build-hipporag.log 2>&1
  code=$?
  [ $code -eq 0 ] && break
  sleep 300
done
#!/bin/sh
# Rebuild HippoRAG on flex. The response cache keeps every chunk that worked, so
# each retry only re-asks the handful the model answered with the wrong JSON key.
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
LOG=runs/musique990/logs/build-hipporag-flex.log
for attempt in 1 2 3 4; do
  echo "$(date -u +%FT%TZ) hipporag flex attempt $attempt" >> "$LOG"
  PYTHONPATH=. RECRAG_ROUTE=flex .venv-hipporag/bin/python runs/musique990/scripts/build_other.py hipporag >> "$LOG" 2>&1
  code=$?
  [ $code -eq 0 ] && { echo "$(date -u +%FT%TZ) BUILT" >> "$LOG"; break; }
  sleep 20
done
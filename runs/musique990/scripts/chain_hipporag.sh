#!/bin/sh
# Build the HippoRAG index on the Mac once the agent cells are done and memory is free.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
LOG=runs/musique990/logs/chain_hipporag.log
while pgrep -f 'run_cells.py retrieve-agent' > /dev/null 2>&1; do sleep 120; done
echo "$(date -u +%FT%TZ) agent done, starting hipporag build" >> "$LOG"
PYTHONPATH=. nohup .venv-hipporag/bin/python runs/musique990/scripts/build_other.py hipporag \
  >> runs/musique990/logs/build-hipporag.log 2>&1 &
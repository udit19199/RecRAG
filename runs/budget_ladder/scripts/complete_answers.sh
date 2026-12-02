#!/bin/sh
# Usage: complete_answers.sh <file with one cell path per line>
# Answers pending ladder cells one at a time, so the status summary never
# parses every cell's results at once (k200 cells are ~160 MB each).
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
log=runs/budget_ladder/logs/answer_cells.log
for cell in $(cat "$1"); do
  for attempt in $(seq 1 20); do
    echo "## $cell attempt $attempt $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> "$log"
    PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/ladder.py answer --cells "$cell" --workers "${RECRAG_ANSWER_RUN_WORKERS:-3}" >> "$log" 2>&1 && break
    sleep 300
  done
done
echo "## all cells attempted $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> "$log"

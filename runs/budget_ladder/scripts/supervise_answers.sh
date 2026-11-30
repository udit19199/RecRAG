#!/bin/sh
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/STATUS.md
attempts=0
while [ "$attempts" -lt 300 ]; do
  if grep -q '^stage: done' "$status" 2>/dev/null; then
    exit 0
  fi
  if pgrep -f 'ladder.py answer' >/dev/null 2>&1; then
    sleep 30
    continue
  fi
  reset=$(sed -n 's/.*reset_seconds[^0-9]*\([0-9][0-9]*\).*/\1/p' "$status" 2>/dev/null | head -1)
  if [ -n "$reset" ] && [ "$reset" -gt 60 ] 2>/dev/null; then
    echo "## cooldown: sleeping ${reset}s until usage-limit reset" >> runs/budget_ladder/logs/answer.log
    sleep "$reset"
  fi
  attempts=$((attempts + 1))
  echo "## answer attempt $attempts $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> runs/budget_ladder/logs/answer.log
  sleep 45
  PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/ladder.py answer --workers "${RECRAG_ANSWER_RUN_WORKERS:-4}" >> runs/budget_ladder/logs/answer.log 2>&1
done
exit 1

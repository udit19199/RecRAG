#!/bin/sh
# Two judge workers sets, one per Claude account: even file numbers and odd ones.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
PENDING=runs/fresh500/judge/judge_pending
STATUS=runs/fresh500/status/slice5-judge.md
EVEN=$(seq 0 2 400 | paste -sd, -)
ODD=$(seq 1 2 401 | paste -sd, -)
while :; do
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending \
    --workers 4 --only "$EVEN" >> "$PENDING/runner-even.log" 2>&1 &
  a=$!
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending \
    --workers 4 --only "$ODD" >> "$PENDING/runner-odd.log" 2>&1 &
  b=$!
  wait $a $b
  if grep -qi 'rate limit' "$STATUS"; then
    echo "cooldown at $(date -u +%Y-%m-%dT%H:%M:%SZ); waiting 5m" >> "$PENDING/runner-split.log"
    sleep 300
  else
    break
  fi
done

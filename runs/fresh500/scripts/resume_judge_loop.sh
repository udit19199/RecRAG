#!/bin/sh
# Resume the Haiku judge after the account rate limit clears, and retry while it is still limited.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
JUDGE=runs/fresh500/judge
PENDING=$JUDGE/judge_pending
RESET_EPOCH=${RESET_EPOCH:-1796233860}
now=$(date +%s)
delay=$((RESET_EPOCH - now))
[ "$delay" -gt 0 ] && sleep "$delay"
attempt=0
while [ "$attempt" -lt 10 ]; do
  attempt=$((attempt + 1))
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/judge_available.py >> "$JUDGE/judge_available.log" 2>&1
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending --workers 12 >> "$PENDING/runner.log" 2>&1
  if grep -qi 'rate limit' runs/fresh500/status/slice5-judge.md; then
    echo "attempt $attempt hit the rate limit at $(date -u +%Y-%m-%dT%H:%M:%SZ); sleeping 15m" >> "$JUDGE/cooldown-resume.log"
    sleep 300
    continue
  fi
  echo "attempt $attempt finished without a rate-limit stop at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$JUDGE/cooldown-resume.log"
  break
done

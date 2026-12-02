#!/bin/sh
# Gold-fact judging for HotpotQA and Natural Questions, waiting out cooldowns.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
D=runs/fact_verdicts/other
mkdir -p "$D/status"
while :; do
  PYTHONPATH=. RECRAG_JUDGE_DIR=$D RECRAG_JUDGE_STATUS=$D/status/judge.md \
    .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending --workers 16 \
    >> "$D/runner.log" 2>&1
  if grep -qi 'rate limit' "$D/status/judge.md"; then
    echo "cooldown at $(date -u +%Y-%m-%dT%H:%M:%SZ); waiting 5m" >> "$D/runner.log"
    sleep 300
  else
    break
  fi
done

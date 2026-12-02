#!/bin/sh
# Run the answer judge for HotpotQA, Natural Questions and MuSiQue, and wait out
# Claude account cooldowns instead of stopping.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
while :; do
  PYTHONPATH=. RECRAG_JUDGE_DIR=runs/answer_verdicts/other \
    RECRAG_JUDGE_STATUS=runs/answer_verdicts/other/status/judge.md \
    .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 2 \
    >> runs/answer_verdicts/other/runner.log 2>&1
  if grep -qi 'rate limit' runs/answer_verdicts/other/status/judge.md; then
    echo "cooldown at $(date -u +%Y-%m-%dT%H:%M:%SZ); waiting 10m" >> runs/answer_verdicts/other/runner.log
    sleep 600
  else
    break
  fi
done

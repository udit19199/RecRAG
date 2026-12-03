#!/bin/sh
# Wait for the Cypher probe answers, judge the new pairs, and write the paired comparison.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
LOG=runs/fresh500/work/overnight_probe.log
while :; do
  n=$(wc -l < runs/fresh500/work/cypher_probe/results.jsonl 2>/dev/null || echo 0)
  if [ "$n" -ge 239 ] || ! pgrep -f probe_answer > /dev/null 2>&1; then break; fi
  sleep 60
done
echo "$(date -u +%FT%TZ) answers done: $n" >> "$LOG"
PYTHONPATH=. .venv/bin/python runs/answer_verdicts/multihop/export.py >> "$LOG" 2>&1
PYTHONPATH=. RECRAG_JUDGE_DIR=runs/answer_verdicts/multihop   RECRAG_JUDGE_STATUS=runs/answer_verdicts/multihop/status/judge.md   .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 4 >> "$LOG" 2>&1
echo "$(date -u +%FT%TZ) judged" >> "$LOG"

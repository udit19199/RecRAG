#!/bin/sh
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/retrieval/STATUS.md
attempts=0
while [ "$attempts" -lt 80 ]; do
  if grep -q '^stage: done' "$status" 2>/dev/null; then
    exit 0
  fi
  if pgrep -f 'ladder.py retrieve hipporag natural_questions' >/dev/null 2>&1 ||
     pgrep -f 'resume_hipporag_nq.sh' >/dev/null 2>&1; then
    sleep 30
    continue
  fi
  attempts=$((attempts + 1))
  echo "## supervisor attempt $attempts $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> runs/budget_ladder/logs/retrieve_all.log
  sh runs/budget_ladder/scripts/resume_hipporag_nq.sh >> runs/budget_ladder/logs/resume_nq_stdout.log 2>&1
done
exit 1

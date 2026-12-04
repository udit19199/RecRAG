#!/bin/sh
# Finish the MuSiQue HippoRAG cell after retrieval, using the shared answer judge.
set -eu
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
LOG=runs/musique990/logs/finish-hipporag.log
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
mark_failed() {
  printf 'stage: failed\nprogress: %s\nlast error: %s\nupdated: %s\n' "$1" "$2" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > runs/musique990/STATUS.md
  say "failed: $1: $2"
  exit 1
}
rows() { [ -f "$1" ] && wc -l < "$1" | tr -d ' ' || echo 0; }

RPID=$(cat runs/musique990/logs/retrieve-hipporag.pid)
say "waiting for retrieval pid $RPID"
while kill -0 "$RPID" 2>/dev/null; do sleep 60; done
[ "$(rows runs/musique990/cells/hipporag/k20/retrieval.jsonl)" = 990 ] || mark_failed "hipporag retrieval" "expected 990 rows"
say "retrieval complete; answers starting"
PYTHONPATH=. RECRAG_ROUTE=flex .venv-hipporag/bin/python runs/musique990/scripts/run_cells.py answer-cell hipporag k20 --workers 3 >> runs/musique990/logs/answer-hipporag.log 2>&1 || mark_failed "hipporag answers" "answer-cell exited nonzero"
[ "$(rows runs/musique990/cells/hipporag/k20/results.jsonl)" = 990 ] || mark_failed "hipporag answers" "expected 990 rows"
say "answers complete; validating rows"
PYTHONPATH=. .venv-hipporag/bin/python runs/musique990/scripts/run_cells.py validate > runs/musique990/logs/validate-hipporag.log 2>&1 || say "validation reported problems; see validate-hipporag.log"
PYTHONPATH=. .venv-hipporag/bin/python runs/musique990/scripts/run_cells.py summarize > runs/musique990/logs/summarize-hipporag.log 2>&1 || true

say "exporting shared answer judge items"
PYTHONPATH=. .venv/bin/python runs/answer_verdicts/other/export.py >> runs/musique990/logs/judge-hipporag.log 2>&1
say "running shared answer judge"
attempt=0
while :; do
  attempt=$((attempt + 1))
  PYTHONPATH=. RECRAG_JUDGE_DIR=runs/answer_verdicts/other RECRAG_JUDGE_STATUS=runs/answer_verdicts/other/status/judge.md .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 4 >> runs/musique990/logs/judge-hipporag.log 2>&1 && break
  if grep -qi 'rate limit' runs/answer_verdicts/other/status/judge.md 2>/dev/null && [ "$attempt" -lt 8 ]; then
    say "answer judge rate limited; waiting 10 minutes"
    sleep 600
  else
    mark_failed "answer judging" "runner exited nonzero"
  fi
done

say "exporting gold-fact judge items"
PYTHONPATH=. RECRAG_FACT_OUT=runs/musique990/judge .venv/bin/python runs/musique990/scripts/judge_cell.py >> runs/musique990/logs/judge-hipporag.log 2>&1
say "running gold-fact judge"
attempt=0
while :; do
  attempt=$((attempt + 1))
  PYTHONPATH=. RECRAG_JUDGE_DIR=runs/musique990/judge RECRAG_JUDGE_STATUS=runs/musique990/status/facts.md .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending --workers 4 >> runs/musique990/logs/judge-hipporag.log 2>&1 && break
  if grep -qi 'rate limit' runs/musique990/status/facts.md 2>/dev/null && [ "$attempt" -lt 8 ]; then
    say "fact judge rate limited; waiting 10 minutes"
    sleep 600
  else
    mark_failed "gold-fact judging" "runner exited nonzero"
  fi
done

say "scoring"
PYTHONPATH=. .venv/bin/python runs/musique990/scripts/score_facts.py > runs/musique990/analysis/facts_summary.txt 2>&1
PYTHONPATH=. .venv/bin/python runs/scripts/compact_results.py \
  runs/musique990/cells/rag/k10 runs/musique990/cells/rag/k20 runs/musique990/cells/rag/k50 runs/musique990/cells/rag/k100 \
  runs/musique990/cells/graphrag/agent runs/musique990/cells/graphrag_nograph/agent_flex runs/musique990/cells/raptor/k20 runs/musique990/cells/hipporag/k20 \
  --table runs/musique990/results_by_hop.csv >> runs/musique990/logs/judge-hipporag.log 2>&1
printf 'stage: done\nprogress: hipporag k20 retrieval, answers and judging complete\nlast error: none\nupdated: %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > runs/musique990/STATUS.md
say "done"

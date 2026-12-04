#!/bin/sh
# Finish the MuSiQue HippoRAG cell after the index build exits.
set -eu
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
LOG=runs/musique990/logs/chain-hipporag-finish.log
PIDFILE=runs/musique990/logs/build-hipporag-finish.pid
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
say "waiting for build pid $(cat "$PIDFILE")"
while kill -0 "$(cat "$PIDFILE")" 2>/dev/null; do sleep 60; done
grep -q '^stage: done' runs/musique990/STATUS.md || { say "build did not finish"; exit 1; }
say "build done; retrieval starting"
PYTHONPATH=. RECRAG_ROUTE=flex .venv-hipporag/bin/python runs/musique990/scripts/run_cells.py retrieve-hipporag 20 --workers 2 >> runs/musique990/logs/retrieve-hipporag.log 2>&1
say "retrieval done; answers starting"
PYTHONPATH=. RECRAG_ROUTE=flex .venv-hipporag/bin/python runs/musique990/scripts/run_cells.py answer-cell hipporag k20 --workers 3 >> runs/musique990/logs/answer-hipporag.log 2>&1
say "answers done; judge export starting"
PYTHONPATH=. RECRAG_FACT_OUT=runs/musique990/judge .venv/bin/python runs/musique990/scripts/judge_cell.py >> runs/musique990/logs/judge-hipporag.log 2>&1
say "answer judging starting"
PYTHONPATH=. RECRAG_JUDGE_DIR=runs/musique990/judge RECRAG_JUDGE_STATUS=runs/musique990/status/answers.md .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 4 >> runs/musique990/logs/judge-hipporag.log 2>&1
say "fact judging starting"
PYTHONPATH=. RECRAG_JUDGE_DIR=runs/musique990/judge RECRAG_JUDGE_STATUS=runs/musique990/status/facts.md .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending --workers 4 >> runs/musique990/logs/judge-hipporag.log 2>&1
say "scoring starting"
PYTHONPATH=. .venv/bin/python runs/musique990/scripts/judge_cell.py score >> runs/musique990/logs/judge-hipporag.log 2>&1
PYTHONPATH=. .venv/bin/python runs/musique990/scripts/score_facts.py > runs/musique990/analysis/facts_summary.txt 2>&1
say "done"

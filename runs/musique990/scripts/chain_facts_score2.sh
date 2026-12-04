#!/bin/sh
# Rescore MuSiQue gold facts once the RAPTOR task batch finishes.
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
while pgrep -f 'haiku_claude_runner.py judge_pending' > /dev/null 2>&1; do sleep 60; done
PYTHONPATH=. .venv/bin/python runs/musique990/scripts/score_facts.py \
  > runs/musique990/analysis/facts_summary.txt 2>&1
echo "$(date -u +%FT%TZ) rescored with RAPTOR" >> runs/musique990/analysis/facts_summary.txt
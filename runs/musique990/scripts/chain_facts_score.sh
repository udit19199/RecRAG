#!/bin/sh
# When the MuSiQue fact judge finishes, score the verdicts and keep the summary.
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
while pgrep -f 'haiku_claude_runner.py judge_pending' > /dev/null 2>&1; do sleep 120; done
mkdir -p runs/musique990/analysis
PYTHONPATH=. .venv/bin/python runs/musique990/scripts/score_facts.py \
  > runs/musique990/analysis/facts_summary.txt 2>&1
echo "$(date -u +%FT%TZ) scored" >> runs/musique990/analysis/facts_summary.txt
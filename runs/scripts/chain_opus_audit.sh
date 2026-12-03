#!/bin/sh
# Run the Opus answer audit once the MuSiQue fact judge has finished.
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
while pgrep -f 'haiku_claude_runner.py judge_pending' > /dev/null 2>&1; do sleep 60; done
cp /tmp/sample_full.json runs/audit/opus_2026-12-04/sample.json
PYTHONPATH=. .venv/bin/python runs/scripts/opus_audit.py run --workers 6 \
  > runs/audit/opus_2026-12-04/run.log 2>&1
echo "$(date -u +%FT%TZ) audit finished" >> runs/audit/opus_2026-12-04/run.log
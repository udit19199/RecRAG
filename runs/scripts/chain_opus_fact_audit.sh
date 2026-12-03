#!/bin/sh
# After the Opus answer audit, audit the MuSiQue gold-fact verdicts.
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG || exit 1
LOG=runs/audit/opus_2026-12-04/run.log
while ! grep -q 'audit finished' "$LOG" 2>/dev/null; do sleep 60; done
PYTHONPATH=. .venv/bin/python runs/scripts/opus_fact_audit.py run --workers 4 \
  > runs/audit/opus_2026-12-04/facts/run.log 2>&1
echo "$(date -u +%FT%TZ) fact audit finished" >> runs/audit/opus_2026-12-04/facts/run.log
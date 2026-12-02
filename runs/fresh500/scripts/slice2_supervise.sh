#!/bin/bash
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
RUN_DIR="runs/fresh500/status/slice2-run"
SLICE1_STATUS="runs/fresh500/status/slice1.md"

while :; do
  if grep -iq '^stage:[[:space:]]*done' "$SLICE1_STATUS" 2>/dev/null; then
    break
  fi
  sleep 600
done

mkdir -p "$RUN_DIR"
cat > "$RUN_DIR/STATUS.md" <<STATUS
stage: running
progress: slice1 done; starting HippoRAG retrieval with 3 answer workers reserved
last error: none
updated: $(date -u '+%Y-%m-%d %H:%M:%S UTC')
STATUS

PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py run --workers 3 >> "$RUN_DIR/driver.log" 2>&1 &
driver_pid=$!
echo "$driver_pid" > "$RUN_DIR/driver.pid"
exec "$HOME/.agents/skills/long-runs/scripts/waitrun" "$RUN_DIR" 12

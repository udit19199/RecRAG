#!/bin/sh
set -u

ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
JUDGE=runs/fresh500/judge
PENDING=$JUDGE/judge_pending
RESET_EPOCH=1796215800
mkdir -p "$PENDING"

now=$(date +%s)
delay=$((RESET_EPOCH - now + 20))
if [ "$delay" -gt 0 ]; then
  sleep "$delay"
fi

attempt=0
while [ "$attempt" -lt 12 ]; do
  attempt=$((attempt + 1))
  key=$(.venv/bin/python - <<'PY'
from pathlib import Path
import yaml
print(yaml.safe_load((Path.home()/'.relay/config.yaml').read_text())['access']['api-keys'][0])
PY
)
  probe=$(ANTHROPIC_BASE_URL=http://127.0.0.1:8317 ANTHROPIC_API_KEY="$key" claude --bare -p --model haiku --output-format json --no-session-persistence 'Reply only yes' 2>$JUDGE/haiku-probe.stderr)
  printf '%s' "$probe" > $JUDGE/haiku-probe.json
  if .venv/bin/python - <<'PY'
import json
from pathlib import Path
try:
    result = json.loads(Path('runs/fresh500/judge/haiku-probe.json').read_text())
except Exception as exc:
    raise SystemExit(1) from exc
usage = result.get('modelUsage') or {}
if result.get('is_error') or 'claude-haiku-5-5' not in usage:
    raise SystemExit(1)
PY
  then
    PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/judge_available.py >> $JUDGE/judge_available.log 2>&1
    PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 1 >> $JUDGE/answers/runner.log 2>&1
    if [ -f "$PENDING/runner.pid" ] && kill -0 "$(cat "$PENDING/runner.pid")" 2>/dev/null; then
      echo "runner already running" >> $JUDGE/cooldown-resume.log
    else
      nohup .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py judge_pending --workers 4 >> "$PENDING/runner.log" 2>&1 &
      echo $! > "$PENDING/runner.pid"
    fi
    ln -sf ../../status/slice5-judge.md "$PENDING/STATUS.md"
    if [ -f "$PENDING/waitrun.pid" ] && kill -0 "$(cat "$PENDING/waitrun.pid")" 2>/dev/null; then
      echo "waitrun already running" >> $JUDGE/cooldown-resume.log
    else
      nohup "$HOME/.agents/skills/long-runs/scripts/waitrun" "$PENDING" 12 > $JUDGE/waitrun.out 2>&1 &
      echo $! > "$PENDING/waitrun.pid"
    fi
    echo "probe succeeded on attempt $attempt; runner resumed at $(date -u +%Y-%m-%dT%H:%M:%SZ)" > $JUDGE/cooldown-resume.log
    exit 0
  fi
  echo "probe failed on attempt $attempt at $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> $JUDGE/cooldown-resume.log
  sleep 600
done

cat > runs/fresh500/status/slice5-judge.md <<EOF
stage: blocked
phase: judge_pending
progress: probes exhausted before the Claude Haiku cooldown cleared
last error: see runs/fresh500/judge/haiku-probe.json and runs/fresh500/judge/haiku-probe.stderr
updated: $(date -u +%Y-%m-%dT%H:%M:%S+00:00)
EOF
exit 1

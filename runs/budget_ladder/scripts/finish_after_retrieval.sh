#!/bin/sh
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/STATUS.md
write_fail() {
  printf 'stage: failed\nprogress: %s\nlast error: %s\nupdated: %s\n' "$1" "$2" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$status"
}
driver=$(cat runs/budget_ladder/retrieval.pid)
while kill -0 "$driver" 2>/dev/null; do sleep 30; done
if ! grep -q '^stage: done' runs/budget_ladder/retrieval/STATUS.md 2>/dev/null; then
  write_fail retrieval 'retrieval did not finish done'
  exit 1
fi
printf 'stage: running\nprogress: building cells\nlast error: none\nupdated: %s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$status"
if ! PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/ladder.py build --normal-cells >> runs/budget_ladder/logs/build.log 2>&1; then
  write_fail build "$(tail -2 runs/budget_ladder/logs/build.log | tr '\n' ' ')"
  exit 1
fi
if ! PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/ladder.py validate >> runs/budget_ladder/logs/validate.log 2>&1; then
  write_fail validate "$(tail -2 runs/budget_ladder/logs/validate.log | tr '\n' ' ')"
  exit 1
fi
PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/ladder.py answer --workers 2 >> runs/budget_ladder/logs/answer.log 2>&1

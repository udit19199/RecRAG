#!/bin/sh
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/retrieval/STATUS.md
write_status() {
  printf 'stage: %s\nprogress: %s\nlast error: %s\nupdated: %s\n' "$1" "$2" "$3" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$status"
}
write_status running 'hipporag natural_questions resume' none
err=$(nice -n 10 env PYTHONPATH=. .venv-hipporag/bin/python runs/budget_ladder/scripts/ladder.py retrieve hipporag natural_questions --root runs/budget_ladder 2>&1)
code=$?
printf '\n## hipporag natural_questions resume %s\n%s\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$err" >> runs/budget_ladder/logs/retrieve_all.log
if [ "$code" -ne 0 ]; then
  write_status failed 'hipporag natural_questions resume' "$(printf '%s' "$err" | tail -2 | tr '\n' ' ')"
  exit "$code"
fi
write_status done 'raptor and hipporag top-200 retrieval complete for 3 datasets' none

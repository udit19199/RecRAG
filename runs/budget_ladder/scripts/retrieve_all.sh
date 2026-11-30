#!/bin/sh
set -u
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/retrieval/STATUS.md
write_status() {
  printf 'stage: %s\nprogress: %s\nlast error: %s\nupdated: %s\n' "$1" "$2" "$3" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$status"
}
write_status running starting none
for method in raptor hipporag; do
  for dataset in multihop_rag hotpotqa natural_questions; do
    write_status running "$method $dataset" none
    if [ "$method" = hipporag ]; then py=.venv-hipporag/bin/python; else py=.venv/bin/python; fi
    err=$(nice -n 10 env PYTHONPATH=. "$py" runs/budget_ladder/scripts/ladder.py retrieve "$method" "$dataset" --root runs/budget_ladder 2>&1)
    code=$?
    printf '\n## %s %s %s\n%s\n' "$method" "$dataset" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" "$err" >> runs/budget_ladder/logs/retrieve_all.log
    if [ "$code" -ne 0 ]; then
      write_status failed "$method $dataset" "$(printf '%s' "$err" | tail -2 | tr '\n' ' ')"
      exit "$code"
    fi
  done
done
write_status done 'raptor and hipporag top-200 retrieval complete for 3 datasets' none

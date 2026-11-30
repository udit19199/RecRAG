#!/bin/sh
cd /Users/uditagarwal19199/Workspace/HPE/RecRAG
status=runs/budget_ladder/retrieval/STATUS.md
driver=$(cat runs/budget_ladder/retrieval.pid)
while kill -0 "$driver" 2>/dev/null; do
  progress=$(find runs/budget_ladder/retrieval -name '*_top200.jsonl' -type f | sort | while read -r f; do
    printf '%s %s/500; ' "$(basename "$(dirname "$f")")/$(basename "$f" _top200.jsonl)" "$(wc -l < "$f" | tr -d ' ')"
  done)
  printf 'stage: running\nprogress: %s\nlast error: none\nupdated: %s\n' "$progress" "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$status"
  sleep 60
done

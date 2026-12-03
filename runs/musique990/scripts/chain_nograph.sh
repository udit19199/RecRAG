#!/bin/sh
# When the live agent shards finish, start the graph-off shards.
set -u
ROOT=/Users/uditagarwal19199/Workspace/HPE/RecRAG
cd "$ROOT" || exit 1
LOG=runs/musique990/logs/chain_nograph.log
while pgrep -f 'retrieve-agent live' > /dev/null 2>&1; do sleep 120; done
echo "$(date -u +%FT%TZ) live shards done, starting nograph" >> "$LOG"
for s in 0 1 2; do
  PYTHONPATH=. nohup .venv/bin/python runs/musique990/scripts/run_cells.py retrieve-agent nograph $s 3     >> "runs/musique990/logs/agent-nograph-$s.log" 2>&1 &
done

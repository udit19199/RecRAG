#!/bin/sh
# Keep the Mac-to-VM Relay conduit alive for the VM judges.
# The conduit forwards the VM's 127.0.0.1:8317 to this Mac's Relay.
set -u
LOG=/tmp/relay_conduit_supervisor.log
while :; do
  if ! pgrep -f relay_conduit_mac.py >/dev/null 2>&1; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) conduit down, restarting" >> "$LOG"
    nohup python3 /Users/uditagarwal19199/Workspace/HPE/RecRAG/runs/scripts/relay_conduit_mac.py >> /tmp/relay_conduit.log 2>&1 &
    sleep 8
  fi
  sleep 45
done

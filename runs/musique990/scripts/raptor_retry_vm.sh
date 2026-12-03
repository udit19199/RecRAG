#!/bin/sh
# Keep trying the RAPTOR build until it succeeds; it resumes from its saved tree.
cd /data/home/work/RecRAG || exit 1
for attempt in 1 2 3 4 5 6; do
  echo "$(date -u +%FT%TZ) attempt $attempt" >> runs/musique990/logs/build-raptor-vm.log
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/build_other.py raptor >> runs/musique990/logs/build-raptor-vm.log 2>&1
  code=$?
  [ $code -eq 0 ] && break
  sleep 120
done
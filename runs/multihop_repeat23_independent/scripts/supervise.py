from __future__ import annotations

import json, subprocess, sys, time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/multihop_repeat23_independent"
STATUS = RUN / "STATUS.md"


def write(stage, progress, error=""):
    STATUS.write_text(f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\nupdated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def state(group):
    p = RUN / f"status/retrieval-{group}.json"
    return json.loads(p.read_text()) if p.exists() else {"stage": "not started", "progress": ""}


def main():
    write("running", "retrieval starting")
    log = (RUN / "logs/retrieval-all.log").open("a")
    proc = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(RUN / "scripts/retrieval_group.py"), "all"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    while proc.poll() is None:
        time.sleep(30)
        s = state("all")
        write("running", f"retrieval: {s.get('stage')} {s.get('progress')}")
    if proc.returncode:
        write("failed", "retrieval stopped", f"retrieval exited {proc.returncode}")
        raise SystemExit(proc.returncode)
    write("running", "merging independent retrieval")
    subprocess.run([str(ROOT / ".venv/bin/python"), str(RUN / "scripts/merge_build.py")], cwd=ROOT, check=True)
    write("running", "answering and judging")
    subprocess.run([str(ROOT / ".venv/bin/python"), str(RUN / "scripts/answer_runner.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write("failed", "corrected repeat run stopped", repr(exc)[:700])
        raise

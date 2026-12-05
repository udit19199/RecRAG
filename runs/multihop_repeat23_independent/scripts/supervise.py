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
    procs = {}
    for group in ["graph", "other"]:
        log = (RUN / f"logs/retrieval-{group}.log").open("a")
        procs[group] = subprocess.Popen([str(ROOT / ".venv/bin/python"), str(RUN / "scripts/retrieval_group.py"), group], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    while procs:
        time.sleep(30)
        parts = []
        for group, proc in list(procs.items()):
            code = proc.poll()
            s = state(group)
            parts.append(f"{group}: {s.get('stage')} {s.get('progress')}")
            if code is not None:
                procs.pop(group)
                if code != 0:
                    write("failed", "; ".join(parts), f"{group} retrieval exited {code}")
                    raise SystemExit(code)
        write("running", "; ".join(parts))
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

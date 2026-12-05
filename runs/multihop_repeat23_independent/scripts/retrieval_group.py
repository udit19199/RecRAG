from __future__ import annotations

import argparse, json, subprocess, sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))
from common import RUN, retrieval_jobs, work

PY = {True: ROOT / ".venv-hipporag/bin/python", False: ROOT / ".venv/bin/python"}


def group_jobs(group: str):
    jobs = retrieval_jobs()
    if group == "graph":
        return [j for j in jobs if j["method"] == "graphrag"]
    if group == "other":
        return [j for j in jobs if j["method"] != "graphrag"]
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["graph", "other", "all"])
    args = parser.parse_args()
    jobs = group_jobs(args.group)
    status = RUN / f"status/retrieval-{args.group}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    for number, job in enumerate(jobs, 1):
        folder = work(job["half"], job["method"], job["k"], job["rep"], job["subset"])
        done = sum(1 for line in (folder / "medium-shard-0/retrieval.jsonl").open()) if (folder / "medium-shard-0/retrieval.jsonl").exists() else 0
        expected = 500 if job["subset"] == "all" else 250
        if done >= expected:
            continue
        status.write_text(json.dumps({"stage": "running", "progress": f"{number}/{len(jobs)} {job}", "updated": datetime.now(UTC).isoformat()}, indent=1))
        cmd = [
            str(PY[job["method"] == "hipporag"]),
            str(ROOT / "runs/multihop_repeat23_independent/scripts/retrieve_worker.py"),
            "--half", job["half"], "--method", job["method"], "--k", str(job["k"]),
            "--repeat", str(job["rep"]), "--subset", job["subset"], "--shard", "0", "--shards", "1",
            "--workers", "1",
        ]
        log = RUN / "logs" / f"{args.group}-{number}.log"
        with log.open("a") as out:
            result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            status.write_text(json.dumps({"stage": "failed", "progress": f"{number}/{len(jobs)} {job}", "error": f"exit {result.returncode}; see {log}", "updated": datetime.now(UTC).isoformat()}, indent=1))
            raise SystemExit(result.returncode)
    status.write_text(json.dumps({"stage": "done", "progress": f"{len(jobs)}/{len(jobs)}", "updated": datetime.now(UTC).isoformat()}, indent=1))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse, json, subprocess, sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))
from common import RUN, retrieval_jobs, shard_prefix, work

PY = {True: ROOT / ".venv-hipporag/bin/python", False: ROOT / ".venv/bin/python"}


def done_count(folder: Path, prefix: str) -> int:
    ids = set()
    for path in sorted(folder.glob(f"{prefix}-*/retrieval.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("retrieval_error"):
                    ids.add(row["record_id"])
    return len(ids)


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
        done = done_count(folder, shard_prefix(job["method"], job["k"]))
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
        if job["method"] == "graphrag":
            commands = []
            for shard in [0, 1, 2]:
                shard_cmd = list(cmd)
                shard_cmd[shard_cmd.index("--shard") + 1] = str(shard)
                shard_cmd[shard_cmd.index("--shards") + 1] = "3"
                commands.append((shard, shard_cmd))
            logs = []
            procs = []
            for shard, shard_cmd in commands:
                log = RUN / "logs" / f"{args.group}-{number}-s{shard}.log"
                out = log.open("a")
                logs.append((out, log))
                procs.append(subprocess.Popen(shard_cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT))
            codes = [proc.wait() for proc in procs]
            for out, _ in logs:
                out.close()
            if any(codes):
                status.write_text(json.dumps({"stage": "failed", "progress": f"{number}/{len(jobs)} {job}", "error": f"shard exits {codes}", "updated": datetime.now(UTC).isoformat()}, indent=1))
                raise SystemExit(next(code for code in codes if code))
        else:
            log = RUN / "logs" / f"{args.group}-{number}.log"
            with log.open("a") as out:
                result = subprocess.run(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            if result.returncode:
                status.write_text(json.dumps({"stage": "failed", "progress": f"{number}/{len(jobs)} {job}", "error": f"exit {result.returncode}; see {log}", "updated": datetime.now(UTC).isoformat()}, indent=1))
                raise SystemExit(result.returncode)
    status.write_text(json.dumps({"stage": "done", "progress": f"{len(jobs)}/{len(jobs)}", "updated": datetime.now(UTC).isoformat()}, indent=1))


if __name__ == "__main__":
    main()

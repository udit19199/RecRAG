from __future__ import annotations

import os, shutil, subprocess, sys, threading, time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "runs/multihop_repeat23"
STATUS = RUN / "STATUS.md"

JOBS = []
for method in ["rag", "graphrag", "raptor", "hipporag"]:
    for k in [100, 10]:
        for rep in [2, 3]:
            src = ROOT / f"runs/fresh500/cells/multihop_rag/{method}/k{k}"
            dst = RUN / f"new500/{method}/k{k}/r{rep}"
            JOBS.append((1000 + k if k == 10 else k, "new500", method, k, rep, src, dst))
for method in ["raptor", "hipporag"]:
    for rep in [2, 3]:
        src = ROOT / f"runs/budget_ladder/cells/multihop_rag/{method}/k100"
        dst = RUN / f"earlier500/{method}/k100/r{rep}"
        JOBS.append((100, "earlier500", method, 100, rep, src, dst))
JOBS.sort(key=lambda x: (x[1] != "new500", x[3] != 100, x[0], x[2], x[4]))


def write(stage: str, progress: str, error: str = "") -> None:
    STATUS.write_text(f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\nupdated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def prepare() -> None:
    for _, half, method, k, rep, src, dst in JOBS:
        dst.mkdir(parents=True, exist_ok=True)
        rows = sum(1 for line in open(src / "retrieval.jsonl") if line.strip())
        if rows != 500:
            raise RuntimeError(f"{src} has {rows} rows")
        if not (dst / "retrieval.jsonl").exists():
            try: os.link(src / "retrieval.jsonl", dst / "retrieval.jsonl")
            except OSError: shutil.copyfile(src / "retrieval.jsonl", dst / "retrieval.jsonl")
        if not (dst / "settings.json").exists():
            shutil.copyfile(src / "settings.json", dst / "settings.json")


def count_done() -> tuple[int, int]:
    done = total = 0
    for *_, src, dst in JOBS:
        total += 500
        p = dst / "results.jsonl"
        if p.exists(): done += sum(1 for line in open(p) if line.strip())
    return done, total


def answer_jobs(jobs) -> None:
    from benchmark import answer_saved
    for _, half, method, k, rep, src, dst in jobs:
        if (dst / "results.jsonl").exists() and sum(1 for _ in open(dst / "results.jsonl")) == 500:
            continue
        write("running", f"answering {half}/{method}/k{k}/r{rep}; total {count_done()[0]}/{count_done()[1]}")
        answer_saved(dst / "retrieval.jsonl")
        rows = sum(1 for _ in open(dst / "results.jsonl"))
        if rows != 500:
            raise RuntimeError(f"{dst}: {rows}/500 answers")


def judge(k: int, jobs) -> None:
    dirs = [dst for *_, kk, rep, src, dst in jobs if kk == k]
    write("running", f"exporting k{k} judges; answers {count_done()[0]}/{count_done()[1]}")
    env = dict(os.environ)
    for command in ["answers", "facts"]:
        subprocess.run([".venv/bin/python", "runs/fresh500/scripts/judge_export_fresh.py", command, *map(str, dirs)], cwd=ROOT, check=True)
    write("running", f"judging k{k} answers")
    subprocess.run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "answers", "--workers", "4"], cwd=ROOT, check=True)
    write("running", f"judging k{k} gold facts")
    subprocess.run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "judge_pending", "--workers", "4"], cwd=ROOT, check=True)


def heartbeat(stop):
    while not stop.wait(60):
        d, t = count_done(); write("running", f"answers {d}/{t}")


def main():
    import yaml
    os.environ["RECRAG_LLM_BASE_URL"] = "http://127.0.0.1:8317/v1"
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    os.environ.setdefault("RECRAG_LLM_API_KEY", yaml.safe_load((Path.home()/".relay/config.yaml").read_text())["access"]["api-keys"][0])
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    os.environ["RECRAG_ANSWER_WORKERS"] = "4"
    prepare()
    stop = threading.Event(); threading.Thread(target=heartbeat,args=(stop,),daemon=True).start()
    try:
        k100=[j for j in JOBS if j[3]==100]; k10=[j for j in JOBS if j[3]==10]
        answer_jobs(k100)
        judge(100,k100)
        answer_jobs(k10)
        judge(10,k10)
        d,t=count_done()
        write("done" if d==t else "failed",f"answers {d}/{t}; judging complete" if d==t else f"answers {d}/{t}")
    except Exception as exc:
        write("failed",f"answers {count_done()[0]}/{count_done()[1]}",repr(exc)[:700])
        raise
    finally: stop.set()

if __name__ == "__main__": main()

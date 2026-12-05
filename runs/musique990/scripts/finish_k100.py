"""Finish the MuSiQue k100 cells after VM retrieval."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/musique990/k100"
LOG = RUN / "logs/finish-k100.log"
STATUS = RUN / "STATUS.md"
BOX = "omarchy-mpv0"
VROOT = "/data/home/work/RecRAG"
CELLS = [("raptor", "k100"), ("hipporag", "k100")]


def say(text):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} {text}\n")


def status(stage, progress, error="none"):
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(f"stage: {stage}\nprogress: {progress}\nlast error: {error}\nupdated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def run(cmd, *, log=None, env=None, check=True):
    say("+ " + " ".join(map(str, cmd)))
    out = subprocess.run(cmd, cwd=ROOT, env=env or os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if log:
        with log.open("a") as f:
            f.write(out.stdout)
    if check and out.returncode:
        raise RuntimeError(f"command exited {out.returncode}: {' '.join(map(str, cmd))}\n{out.stdout[-2000:]}")
    return out


def ibx(args, check=True):
    return run([str(Path.home() / ".local/bin/instabox"), *args], check=check)


def vm_probe():
    script = """
import json, os, subprocess
base='/data/home/work/RecRAG'
out={}
for method in ('raptor','hipporag'):
 p=f'{base}/runs/musique990/cells/{method}/k100/retrieval.jsonl'
 out[method]=sum(1 for _ in open(p)) if os.path.exists(p) else 0
ls=subprocess.run(['tmux','ls'],capture_output=True,text=True).stdout
out['sessions']=ls
print(json.dumps(out))
"""
    out = ibx(["exec", BOX, "--", f"python3 - <<'PY'\n{script}\nPY"])
    for line in reversed(out.stdout.splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            pass
    raise RuntimeError(out.stdout[-1000:])


def wait_retrieval():
    status("running", "waiting for VM retrieval")
    while True:
        probe = vm_probe()
        say(f"retrieval probe {probe}")
        if probe["raptor"] == 990 and probe["hipporag"] == 990:
            return
        active = "musique-raptor-k100" in probe["sessions"] or "musique-hipporag-k100" in probe["sessions"]
        if not active:
            raise RuntimeError(f"VM retrieval stopped before 990 rows: {probe}")
        time.sleep(120)


def pull_cells():
    for method, setup in CELLS:
        local = ROOT / f"runs/musique990/cells/{method}/{setup}"
        local.mkdir(parents=True, exist_ok=True)
        remote_dir = f"{VROOT}/runs/musique990/cells/{method}/{setup}"
        for name in ("retrieval.jsonl", "settings.json"):
            target = local / name
            tmp = RUN / "logs" / f"{method}-{name}.{os.getpid()}"
            ibx(["pull", BOX, f"{remote_dir}/{name}", str(tmp)])
            text = tmp.read_bytes()
            if target.exists() and target.read_bytes() != text:
                raise RuntimeError(f"{target} already exists with different content")
            if not target.exists():
                target.write_bytes(text)
        rows = sum(1 for _ in (local / "retrieval.jsonl").open())
        if rows != 990:
            raise RuntimeError(f"{method}/{setup}: pulled {rows} rows")
        say(f"pulled {method}/{setup}")


def wait_agent_answer():
    pid_file = RUN / "logs/answer-agent-fill100.pid"
    exit_file = RUN / "logs/answer-agent-fill100.exit"
    while pid_file.exists() and not exit_file.exists():
        try:
            os.kill(int(pid_file.read_text().strip()), 0)
        except (ProcessLookupError, ValueError):
            break
        time.sleep(60)
    results = ROOT / "runs/musique990/cells/graphrag/agent_fill100/results.jsonl"
    if sum(1 for _ in results.open()) != 990:
        raise RuntimeError("agent_fill100 answers are incomplete")
    say("agent_fill100 answers complete")


def answer(method, setup):
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    env["RECRAG_ROUTE"] = "flex"
    run([".venv/bin/python", "runs/musique990/scripts/run_cells.py", "answer-cell", method, setup, "--workers", "3"], log=RUN / "logs" / f"answer-{method}-{setup}.log", env=env)
    path = ROOT / f"runs/musique990/cells/{method}/{setup}/results.jsonl"
    if sum(1 for _ in path.open()) != 990:
        raise RuntimeError(f"{method}/{setup}: answers incomplete")


def judge_commands():
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    run([".venv/bin/python", "runs/answer_verdicts/other/export.py"], log=RUN / "logs/judge.log", env=env)
    env2 = env.copy()
    env2["RECRAG_JUDGE_DIR"] = "runs/answer_verdicts/other"
    env2["RECRAG_JUDGE_STATUS"] = "runs/answer_verdicts/other/status/judge.md"
    for attempt in range(8):
        try:
            run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "answers", "--workers", "4"], log=RUN / "logs/judge.log", env=env2)
            break
        except RuntimeError:
            status_path = ROOT / "runs/answer_verdicts/other/status/judge.md"
            if attempt == 7 or not (status_path.exists() and "rate limit" in status_path.read_text().lower()):
                raise
            say("answer judge rate limited; waiting 150 minutes")
            time.sleep(9000)
    env3 = env.copy()
    env3["RECRAG_FACT_OUT"] = "runs/musique990/judge"
    run([".venv/bin/python", "runs/musique990/scripts/judge_cell.py"], log=RUN / "logs/judge.log", env=env3)
    env4 = env.copy()
    env4["RECRAG_JUDGE_DIR"] = "runs/musique990/judge"
    env4["RECRAG_JUDGE_STATUS"] = "runs/musique990/status/facts.md"
    while subprocess.run(["pgrep", "-f", "haiku_claude_runner.py judge_pending"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        say("gold-fact judge already running; waiting")
        time.sleep(300)
    for attempt in range(8):
        try:
            run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "judge_pending", "--workers", "8"], log=RUN / "logs/judge.log", env=env4)
            break
        except RuntimeError:
            status_path = ROOT / "runs/musique990/status/facts.md"
            if attempt == 7 or not (status_path.exists() and "rate limit" in status_path.read_text().lower()):
                raise
            say("gold-fact judge rate limited; waiting 150 minutes")
            time.sleep(9000)
    run([".venv/bin/python", "runs/musique990/scripts/score_facts.py"], log=RUN / "logs/score-facts.log", env=env)


def gzip_raw_results():
    import gzip
    for cell in ("graphrag/agent_fill100", "raptor/k100", "hipporag/k100"):
        path = ROOT / f"runs/musique990/cells/{cell}/results.jsonl"
        target = path.with_suffix(path.suffix + ".gz")
        if not path.exists():
            raise RuntimeError(f"missing {path}")
        with path.open("rb") as source, gzip.open(target, "wb", compresslevel=6) as out:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        say(f"gzipped {path}")


def compact():
    cells = [
        "runs/musique990/cells/rag/k10", "runs/musique990/cells/rag/k20", "runs/musique990/cells/rag/k50", "runs/musique990/cells/rag/k100",
        "runs/musique990/cells/graphrag/agent", "runs/musique990/cells/graphrag_nograph/agent_flex", "runs/musique990/cells/graphrag/agent_fill100",
        "runs/musique990/cells/raptor/k20", "runs/musique990/cells/raptor/k100", "runs/musique990/cells/hipporag/k20", "runs/musique990/cells/hipporag/k100",
    ]
    env = os.environ.copy(); env["PYTHONPATH"] = "."
    run([".venv/bin/python", "runs/scripts/compact_results.py", *cells, "--table", "runs/musique990/results_by_hop.csv"], log=RUN / "logs/compact.log", env=env)


def local_retrieval_complete():
    for method, setup in CELLS:
        path = ROOT / f"runs/musique990/cells/{method}/{setup}/retrieval.jsonl"
        try:
            rows = [json.loads(line) for line in path.open() if line.strip()]
        except (OSError, json.JSONDecodeError):
            return False
        if len(rows) != 990 or len({row["record_id"] for row in rows}) != 990:
            return False
    return True


def main():
    try:
        status("running", "finish chain started")
        if local_retrieval_complete():
            say("local retrieval already complete; skipping VM pull")
        else:
            wait_retrieval()
            pull_cells()
        status("running", "answering k100 cells")
        wait_agent_answer()
        answer("raptor", "k100")
        answer("hipporag", "k100")
        status("running", "validating and judging")
        env = os.environ.copy(); env["PYTHONPATH"] = "."
        run([".venv/bin/python", "runs/musique990/scripts/run_cells.py", "validate"], log=RUN / "logs/validate.log", env=env)
        judge_commands()
        compact()
        gzip_raw_results()
        status("done", "k100 retrieval, answers, judging, scoring and compact results complete")
        say("done")
    except Exception as exc:
        status("failed", "finish chain stopped", repr(exc)[:500])
        say("FAILED " + repr(exc))
        raise


if __name__ == "__main__":
    main()

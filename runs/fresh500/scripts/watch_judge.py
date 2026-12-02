"""Watch for finished fresh500 cells and keep their Haiku judging moving."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

import haiku_claude_runner as runner  # noqa: E402

FRESH = ROOT / "runs/fresh500"
STATUS = FRESH / "status/slice5-watch.md"
POLL_SECONDS = 600
MAX_HOURS = 30


def write_status(stage: str, progress: str, error: str = "none") -> None:
    STATUS.write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error}\n"
        f"updated: {datetime.now(UTC).isoformat(timespec='seconds')}\n"
    )


def run_command(args: list[str], log: Path | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    output = subprocess.PIPE if log is None else open(log, "ab")
    try:
        return subprocess.run(
            args,
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            text=True,
        )
    finally:
        if log is not None:
            output.close()


def pid_running(path: Path) -> bool:
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def coverage(stage: str) -> tuple[int, int]:
    total = 0
    valid = 0
    for path in runner.item_files(stage):
        total += 1
        try:
            runner.validate(stage, runner.number_of(path))
            valid += 1
        except Exception:
            pass
    return valid, total


def launch(stage: str, workers: int) -> int:
    log = runner.JUDGE / stage / "runner.log"
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    with open(log, "ab") as output:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "runs/fresh500/scripts/haiku_claude_runner.py"), stage, "--workers", str(workers)],
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    (runner.JUDGE / stage / "runner.pid").write_text(str(process.pid))
    return process.pid


def slices_done() -> bool:
    names = ["slice1.md", "slice2-hipporag.md", "slice3.md", "slice4.md"]
    for name in names:
        path = FRESH / "status" / name
        if not path.exists():
            return False
        text = path.read_text()
        if not any(line.strip() == "stage: done" for line in text.splitlines()):
            return False
    return True


def main() -> None:
    started = time.time()
    write_status("running", "watching for completed cells")
    while True:
        error = "none"
        try:
            export = run_command(
                [sys.executable, "runs/fresh500/scripts/judge_available.py"],
                runner.JUDGE / "judge_available.log",
                timeout=900,
            )
            if export.returncode != 0:
                error = f"judge_available exited {export.returncode}"
            answer_valid, answer_total = coverage("answers")
            answer_pid = runner.JUDGE / "answers/runner.pid"
            if answer_valid < answer_total and not pid_running(answer_pid):
                launch("answers", 4)
            fact_valid, fact_total = coverage("judge_pending")
            fact_pid = runner.JUDGE / "judge_pending/runner.pid"
            if fact_valid < fact_total and not pid_running(fact_pid):
                launch("judge_pending", 12)
            run_command(
                [sys.executable, "runs/fresh500/scripts/score_fact_judge.py"],
                runner.JUDGE / "score-facts.log",
                timeout=300,
            )
            run_command(
                [sys.executable, "runs/fresh500/scripts/summary.py"],
                runner.JUDGE / "summary.log",
                timeout=120,
            )
            progress = (
                f"fact verdicts {fact_valid}/{fact_total}; answer verdict files {answer_valid}/{answer_total}; "
                f"fact runner {'running' if pid_running(fact_pid) else 'stopped'}"
            )
            write_status("running", progress, error)
            if fact_valid == fact_total and answer_valid == answer_total and slices_done():
                write_status("done", progress, error)
                return
        except Exception as exc:  # noqa: BLE001 - the watcher reports and keeps watching
            write_status("running", "watch iteration failed", repr(exc)[:300])
        if time.time() - started > MAX_HOURS * 3600:
            write_status("failed", "watcher timed out", error)
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()

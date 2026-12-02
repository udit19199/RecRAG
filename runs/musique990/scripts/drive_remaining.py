"""Drive the remaining MuSiQue retrieval and answer cells to completion.

Run from the repo root:
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/drive_remaining.py
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MUSIQUE = ROOT / "runs/musique990"
LOGS = MUSIQUE / "logs"
DRIVER_LOG = LOGS / "driver.log"
RUN_CELLS = ROOT / "runs/musique990/scripts/run_cells.py"
PYTHON = ROOT / ".venv/bin/python"
AGENT_SHARDS = 3


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(message: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    with DRIVER_LOG.open("a", encoding="utf-8") as file:
        file.write(f"{now()} {message}\n")
    print(f"{now()} {message}", flush=True)


def write_status(stage: str, progress: str, error: str = "none") -> None:
    (MUSIQUE / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error}\nupdated: {now()}\n"
    )


def pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_pid(name: str) -> int | None:
    path = LOGS / name
    if not path.exists():
        return None
    try:
        return int(path.read_text().strip())
    except ValueError:
        return None


def wait_for_pid(pid: int | None, label: str) -> None:
    if pid is None or not pid_running(pid):
        log(f"{label} is not running")
        return
    log(f"waiting for {label} pid {pid}")
    write_status("running", f"waiting for {label}")
    while pid_running(pid):
        time.sleep(60)
    log(f"{label} pid {pid} exited")


def command_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    return env


def run_command(
    name: str, args: list[str], extra_env: dict[str, str] | None = None
) -> None:
    write_status("running", name)
    log(f"start {name}: {' '.join(args)}")
    env = command_env()
    if extra_env:
        env.update(extra_env)
    log_path = LOGS / f"{name}.log"
    with log_path.open("ab") as output:
        process = subprocess.Popen(
            [str(PYTHON), str(RUN_CELLS), *args],
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    (LOGS / f"{name}.pid").write_text(f"{process.pid}\n")
    code = process.wait()
    log(f"end {name}: exit {code}")
    if code:
        raise RuntimeError(f"{name} exited with {code}; see {log_path}")


def run_with_one_resume(name: str, args: list[str]) -> None:
    try:
        run_command(name, args)
    except RuntimeError as first:
        log(f"{name} failed once; resuming saved rows after 60s: {first}")
        time.sleep(60)
        run_command(f"{name}-resume", args)


def run_agent_shards(variant: str) -> None:
    write_status("running", f"{variant} agent retrieval shards")
    processes: list[subprocess.Popen] = []
    for shard in range(AGENT_SHARDS):
        name = f"retrieve-{variant}-s{shard}"
        log_path = LOGS / f"{name}.log"
        env = command_env()
        env["RECRAG_WARMUP"] = "0"
        output = log_path.open("ab")
        process = subprocess.Popen(
            [
                str(PYTHON),
                str(RUN_CELLS),
                "retrieve-agent",
                variant,
                str(shard),
                str(AGENT_SHARDS),
            ],
            cwd=ROOT,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        output.close()
        processes.append(process)
        (LOGS / f"{name}.pid").write_text(f"{process.pid}\n")
        log(f"start {name} pid {process.pid}")
    codes = [process.wait() for process in processes]
    for shard, code in enumerate(codes):
        log(f"end {variant} shard {shard}: exit {code}")
    if any(codes):
        raise RuntimeError(f"{variant} agent retrieval shard failed: {codes}")


def run_agent_shards_with_resume(variant: str) -> None:
    try:
        run_agent_shards(variant)
    except RuntimeError as first:
        log(f"{variant} retrieval failed once; resuming saved rows after 60s: {first}")
        time.sleep(60)
        run_agent_shards(variant)


def rag_retrieval_complete() -> bool:
    for setup in ("k10", "k20", "k50", "k100"):
        path = MUSIQUE / "cells" / "rag" / setup / "retrieval.jsonl"
        if not path.exists():
            return False
        with path.open(encoding="utf-8") as file:
            if sum(1 for _ in file) != 990:
                return False
    return True


def graph_complete() -> bool:
    build_json = MUSIQUE / "graphrag" / "build" / "build.json"
    if not build_json.exists():
        return False
    try:
        build = json.loads(build_json.read_text())
        index_dir = Path(build["index_dir"])
    except (ValueError, KeyError):
        return False
    return (index_dir / "graph.complete").exists()


def finish_agent_variant(variant: str) -> None:
    run_agent_shards_with_resume(variant)
    run_command(f"merge-{variant}", ["merge-agent", variant, str(AGENT_SHARDS)])
    method = "graphrag_nograph" if variant == "nograph" else "graphrag"
    run_with_one_resume(
        f"answer-{variant}", ["answer-cell", method, "agent", "--workers", "3"]
    )


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    lock_path = LOGS / "driver.lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another MuSiQue driver is already running")
        write_status("running", "driver waiting for active build and answer processes")
        log("driver started")
        wait_for_pid(read_pid("answer-rag-k100.pid"), "rag k100 answer")
        run_with_one_resume(
            "answer-rag-k100-final", ["answer-cell", "rag", "k100", "--workers", "3"]
        )
        if not rag_retrieval_complete():
            write_status("running", "finishing Normal RAG retrieval")
            run_with_one_resume("retrieve-rag-full", ["retrieve-rag", "--workers", "3"])
        for setup in ["k10", "k50", "k100", "k20"]:
            run_with_one_resume(
                f"answer-rag-{setup}", ["answer-cell", "rag", setup, "--workers", "3"]
            )
        wait_for_pid(read_pid("build-graphrag.pid"), "graph build")
        if not graph_complete():
            write_status(
                "failed", "graph build ended", "graph.complete or build.json missing"
            )
            raise SystemExit("graph build did not complete")
        finish_agent_variant("live")
        finish_agent_variant("nograph")
        with (LOGS / "validate.log").open("ab") as validate_out:
            code = subprocess.run(
                [str(PYTHON), str(RUN_CELLS), "validate"],
                check=False,
                cwd=ROOT,
                env=command_env(),
                stdout=validate_out,
                stderr=subprocess.STDOUT,
            ).returncode
        with (LOGS / "summarize.log").open("ab") as summarize_out:
            subprocess.run(
                [str(PYTHON), str(RUN_CELLS), "summarize"],
                check=False,
                cwd=ROOT,
                env=command_env(),
                stdout=summarize_out,
                stderr=subprocess.STDOUT,
            )
        if code:
            write_status(
                "failed", "validation", "validation incomplete; see validation.json"
            )
            raise SystemExit(code)
        write_status("done", "all MuSiQue retrieval and answer cells complete")
        log("driver finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write_status("failed", "driver stopped", repr(exc)[:500])
        log(f"driver failed: {exc!r}")
        raise

"""Run fresh500 Haiku judge files as independent Claude Code workers.

The worker model and file prompts mirror final500. Claude Code is backed by
Relay because the original Claude Code OAuth route is failing; the canonical
model is checked in every worker reply and must be claude-haiku-5-5.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import ClaimsVerdict, JudgeVerdict, merged_single_passage  # noqa: E402

JUDGE = Path(os.environ.get("RECRAG_JUDGE_DIR") or (ROOT / "runs/fresh500/judge"))
STATUS = Path(os.environ.get("RECRAG_JUDGE_STATUS") or (ROOT / "runs/fresh500/status/slice5-judge.md"))
MODEL = "claude-haiku-5-5"
TIMEOUT_SECONDS = 1200
MAX_ATTEMPTS = 2

state_lock = threading.Lock()
counts = {"done": 0, "failed": 0, "running": 0, "pending": 0, "total": 0}
last_error = "none"
file_digests = {}


def write_status(stage: str, phase: str) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(
        [
            f"stage: {stage}",
            f"phase: {phase}",
            f"progress: {counts['done']}/{counts['total']} valid, {counts['running']} running, {counts['pending']} pending, {counts['failed']} failed",
            f"last error: {last_error}",
            f"updated: {datetime.now(UTC).isoformat(timespec='seconds')}",
            "",
        ]
    )
    with state_lock:
        STATUS.write_text(text)


def relay_key() -> str:
    config = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())
    return config["access"]["api-keys"][0]


def item_files(stage: str) -> list[Path]:
    folder = JUDGE / stage
    pattern = "items-answers-*.json" if stage == "answers" else "items-*.json"
    paths = [path for path in folder.glob(pattern) if path.name.count("-") in (1, 2)]
    paths = sorted(paths, key=number_of)
    if stage not in {"judge", "judge_pending"}:
        return paths
    unique = []
    seen = set()
    for path in paths:
        stat = path.stat()
        cache_key = (stat.st_size, stat.st_mtime_ns)
        if path not in file_digests or file_digests[path][0] != cache_key:
            file_digests[path] = (cache_key, hashlib.sha256(path.read_bytes()).hexdigest())
        digest = file_digests[path][1]
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(path)
    return unique


def number_of(path: Path) -> int:
    return int(path.stem.rsplit("-", 1)[1])


def verdict_path(stage: str, number: int) -> Path:
    folder = JUDGE / stage
    if stage == "answers":
        return folder / f"verdicts-answers-{number:03d}.json"
    return folder / f"verdict-{number:03d}.json"


def item_path(stage: str, number: int) -> Path:
    folder = JUDGE / stage
    if stage == "answers":
        return folder / f"items-answers-{number:03d}.json"
    return folder / f"items-{number:03d}.json"


def validate_answer_verdicts(items_path: Path, path: Path) -> int:
    items = {item["id"] for item in json.loads(items_path.read_text())["answers"]}
    rows = json.loads(path.read_text())
    ids = [row.get("id") for row in rows]
    if sorted(ids) != sorted(items) or len(ids) != len(set(ids)):
        raise ValueError("answer ids differ")
    if any(type(row.get("correct")) is not bool for row in rows):
        raise ValueError("correct is not boolean")
    return len(rows)


def validate(stage: str, number: int) -> int:
    items_path = item_path(stage, number)
    path = verdict_path(stage, number)
    if stage == "answers":
        return validate_answer_verdicts(items_path, path)
    items = {item["id"]: item for item in json.loads(items_path.read_text())["items"]}
    rows = json.loads(path.read_text())
    ids = [row.get("id") for row in rows]
    if sorted(ids) != sorted(items) or len(ids) != len(set(ids)):
        raise ValueError("item ids differ")
    for row in rows:
        if stage == "claims":
            verdict = merged_single_passage(
                ClaimsVerdict.model_validate(row), len(items[row["id"]]["sentences"])
            )
            if len(verdict.sentences) != len(items[verdict.id]["sentences"]) or not all(
                verdict.sentences
            ):
                raise ValueError(f"{verdict.id}: sentence count or empty fact list")
        else:
            verdict = JudgeVerdict.model_validate(row)
            labels = sorted(label for gold in items[verdict.id]["gold"] for label in gold["facts"])
            if sorted(fact.fact for fact in verdict.facts) != labels:
                raise ValueError(f"{verdict.id}: fact labels differ")
    return len(rows)


def prompt_for(stage: str, number: int) -> str:
    base = str(JUDGE / stage)
    if stage == "claims":
        return (
            f"Read the file {base}/items-{number:03d}.json. Follow the instructions in its \"guide\" field exactly for every item in its \"items\" list. "
            f"Write your answer to {base}/verdict-{number:03d}.json as the guide describes. Do not modify any other file. Reply only with \"done\" and the number of items you wrote."
        )
    if stage in {"judge", "judge_pending"}:
        return (
            f"Read the file {base}/items-{number:03d}.md completely (it can be long; read it in parts until the line \"=== END ITEM\" of its last item). It starts with your instructions and then has the items. Follow the instructions exactly for every item. "
            f"Write your answer to {base}/verdict-{number:03d}.json as a JSON array, as the instructions describe. Quotes must be copied character for character from the item text; a line break in the file counts as a space. Do not modify any other file. Reply only with \"done\" and the number of items you wrote."
        )
    return (
        f"Read the file {base}/items-answers-{number:03d}.json. Follow the instructions in its \"guide\" field exactly for every item in its \"answers\" list. "
        f"Write your answer to {base}/verdicts-answers-{number:03d}.json as a JSON array, as the guide describes. Do not modify any other file. Reply only with \"done\" and the number of items you wrote."
    )


def quarantine(stage: str, number: int, attempt: int) -> None:
    path = verdict_path(stage, number)
    if not path.exists():
        return
    failed = (JUDGE / stage / "failed")
    failed.mkdir(exist_ok=True)
    target = failed / f"{path.stem}.attempt{attempt}{path.suffix}"
    counter = 1
    while target.exists():
        counter += 1
        target = failed / f"{path.stem}.attempt{attempt}.{counter}{path.suffix}"
    path.rename(target)


def prepare_verdict_file(stage: str, number: int) -> None:
    path = verdict_path(stage, number)
    if not path.exists():
        path.write_text("[]")


def run_one(stage: str, number: int, attempt: int) -> tuple[bool, str]:
    outdir = JUDGE / stage / "logs"
    outdir.mkdir(exist_ok=True)
    logbase = outdir / f"{number:03d}-attempt{attempt}"
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = "http://127.0.0.1:8317"
    env["ANTHROPIC_API_KEY"] = relay_key()
    command = [
        "claude",
        "--bare",
        "-p",
        "--model",
        "haiku",
        "--output-format",
        "json",
        "--permission-mode",
        "acceptEdits",
        "--permission-prompts",
        "none",
        "--allowedTools",
        "Read,Write,Edit",
        "--disallowedTools",
        "Bash",
        "--no-session-persistence",
        prompt_for(stage, number),
    ]
    prepare_verdict_file(stage, number)
    try:
        finished = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=TIMEOUT_SECONDS,
        )
        logbase.with_suffix(".stdout.json").write_text(finished.stdout)
        logbase.with_suffix(".stderr.txt").write_text(finished.stderr)
        try:
            result = json.loads(finished.stdout)
        except json.JSONDecodeError:
            if finished.returncode != 0:
                return False, f"claude exited {finished.returncode}: {finished.stderr[-200:]}"
            return False, "claude output was not JSON"
        if finished.returncode != 0:
            detail = result.get("result") or finished.stderr[-200:]
            return False, f"claude exited {finished.returncode}: {str(detail)[-240:]}"
        if result.get("is_error"):
            return False, f"claude error {result.get('api_error_code') or result.get('terminal_reason')}: {str(result.get('result'))[-200:]}"
        usage = result.get("modelUsage") or {}
        if MODEL not in usage:
            return False, f"wrong or missing model in usage: {sorted(usage)}"
        validate(stage, number)
        return True, "ok"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {TIMEOUT_SECONDS}s"
    except Exception as exc:  # noqa: BLE001 - worker failure is reported, not hidden
        return False, repr(exc)[:300]


def run_stage(stage: str, workers: int, only: set[int] | None = None) -> bool:
    global last_error
    files = item_files(stage)
    if only is not None:
        files = [path for path in files if number_of(path) in only]
    numbers = [number_of(path) for path in files]
    valid = set()
    failures: dict[int, int] = {}
    for number in numbers:
        try:
            validate(stage, number)
            valid.add(number)
        except Exception:
            pass
    pending = deque(number for number in numbers if number not in valid)
    known = set(numbers)
    counts.update(
        done=len(valid), failed=0, running=0, pending=len(pending), total=len(numbers)
    )
    write_status("running", stage)
    failed: dict[int, str] = {}

    def scan_new_files() -> None:
        if only is not None:
            return
        lock_path = JUDGE / "export.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            paths = item_files(stage)
        for path in paths:
            number = number_of(path)
            if number in known:
                continue
            known.add(number)
            numbers.append(number)
            try:
                validate(stage, number)
                valid.add(number)
            except Exception:
                pending.append(number)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {}
        while True:
            scan_new_files()
            while pending and len(running) < workers:
                number = pending.popleft()
                attempt = failures.get(number, 0) + 1
                if attempt > MAX_ATTEMPTS:
                    failed[number] = f"failed after {MAX_ATTEMPTS} attempts"
                    continue
                quarantine(stage, number, attempt)
                future = pool.submit(run_one, stage, number, attempt)
                running[future] = (number, attempt)
            counts.update(
                done=len(valid),
                failed=len(failed),
                running=len(running),
                pending=len(pending),
                total=len(numbers),
            )
            write_status("running", stage)
            if not running:
                scan_new_files()
                if not pending:
                    break
                continue
            done_futures, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done_futures:
                number, attempt = running.pop(future)
                try:
                    ok, message = future.result()
                except Exception as exc:  # noqa: BLE001
                    ok, message = False, repr(exc)[:300]
                if ok:
                    valid.add(number)
                else:
                    failures[number] = attempt
                    last_error = f"{stage} {number:03d} attempt {attempt}: {message}"
                    rate_limited = "429" in message or "cooling down" in message or "rate_limit" in message
                    if rate_limited:
                        pending.clear()
                        failed[number] = f"stopped at rate limit: {message}"
                    elif attempt < MAX_ATTEMPTS:
                        pending.append(number)
                    else:
                        failed[number] = message
                counts.update(
                    done=len(valid),
                    failed=len(failed),
                    running=len(running),
                    pending=len(pending),
                    total=len(numbers),
                )
                write_status("running", stage)
    counts.update(done=len(valid), failed=len(failed), running=0, pending=0, total=len(numbers))
    if failed:
        last_error = "; ".join(f"{n:03d}: {msg}" for n, msg in sorted(failed.items()))[:800]
        write_status("failed", stage)
        return False
    write_status("done", stage)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["claims", "judge", "judge_pending", "answers"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", help="comma-separated three-digit file numbers")
    args = parser.parse_args()
    only = {int(part) for part in args.only.split(",")} if args.only else None
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("workers must be 1-16")
    ok = run_stage(args.stage, args.workers, only)
    print(("done" if ok else "failed"), args.stage, counts, "last error:", last_error)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

"""Slice 7: answer the saved HotpotQA and Natural Questions K=20 cells.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice7_k20_other.py copy
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice7_k20_other.py check-reasoning
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice7_k20_other.py answer
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice7_k20_other.py validate
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice7_k20_other.py run
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))

import ladder  # noqa: E402

FRESH = ROOT / "runs/fresh500"
BUDGET = ROOT / "runs/budget_ladder"
DATASETS = ("hotpotqa", "natural_questions")
METHODS = ("graphrag", "raptor", "hipporag")
STATUS = FRESH / "status/slice7.md"
RUN_STATUS = FRESH / "status/slice7-run/STATUS.md"
REASONING_CHECK = FRESH / "status/slice7_reasoning_check.json"
VALIDATION = FRESH / "status/slice7_validation.json"
EXPECTED_ROWS = 500
K = 20
MAX_WORKERS = 3

os.environ["RECRAG_HOTPOTQA_ROWS"] = str(ROOT / "runs/final500/hotpotqa/questions_rows.json")
os.environ["RECRAG_NQ_CORPUS_ROWS"] = "0-499"
os.environ["RECRAG_NQ_RECORDS"] = str(ROOT / "runs/final500/natural_questions/records.json")

cooldown_lock = threading.Lock()
cooldowns = {"count": 0, "last": ""}


class WorkerGate:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.active = 0
        self.condition = threading.Condition()

    def acquire(self) -> None:
        with self.condition:
            while self.active >= self.limit:
                self.condition.wait()
            self.active += 1

    def release(self) -> None:
        with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def reduce(self, limit: int) -> None:
        with self.condition:
            self.limit = min(self.limit, limit)


worker_gate = WorkerGate(MAX_WORKERS)


def cells() -> list[tuple[str, str]]:
    return [(dataset, method) for dataset in DATASETS for method in METHODS]


def cell_dir(dataset: str, method: str) -> Path:
    return FRESH / "cells" / dataset / method / "k20"


def write_status(stage: str, progress: str, error: str = "") -> None:
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(text)
    RUN_STATUS.parent.mkdir(parents=True, exist_ok=True)
    RUN_STATUS.write_text(text)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_dir(dataset: str, method: str) -> Path:
    return BUDGET / "cells" / dataset / method / "k20"


def check_source(path: Path) -> None:
    rows = read_jsonl(path / "retrieval.jsonl")
    if len(rows) != EXPECTED_ROWS or len({row["record_id"] for row in rows}) != EXPECTED_ROWS:
        raise RuntimeError(f"{path} has {len(rows)} rows, expected {EXPECTED_ROWS} unique rows")
    if any(row.get("retrieval_error") for row in rows):
        raise RuntimeError(f"{path} has retrieval errors")
    wrong = sum(len(row["retrieval"]["passages"]) != K for row in rows)
    if wrong:
        raise RuntimeError(f"{path} has {wrong} rows whose passage count is not {K}")
    settings = json.loads((path / "settings.json").read_text())
    if settings["llm"]["reasoning_effort"] != "medium":
        raise RuntimeError(f"{path} does not use medium reasoning")


def copy_same(source: Path, target: Path) -> None:
    if target.exists():
        if target.read_bytes() != source.read_bytes():
            raise RuntimeError(f"{target} differs from its source; refusing to overwrite")
        return
    shutil.copyfile(source, target)


def copy_cells() -> None:
    write_status("running", "copying 6 saved K=20 cells; memory budget 1 python process x about 300 MB")
    for dataset, method in cells():
        source = source_dir(dataset, method)
        target = cell_dir(dataset, method)
        check_source(source)
        target.mkdir(parents=True, exist_ok=True)
        copy_same(source / "retrieval.jsonl", target / "retrieval.jsonl")
        copy_same(source / "settings.json", target / "settings.json")
        check_source(target)
        print(f"copied {dataset}/{method}/k20", flush=True)
    write_status("running", "6 saved K=20 cells copied")


def sample_rows() -> list[tuple[Path, dict]]:
    picked = []
    plan = cells()
    for index in range(5):
        dataset, method = plan[index]
        path = cell_dir(dataset, method)
        rows = read_jsonl(path / "retrieval.jsonl")
        if not rows:
            raise RuntimeError(f"{path} has no retrieval rows; run copy first")
        picked.append((path, rows[0]))
    return picked


def output_details(response):
    details = getattr(response.usage, "output_tokens_details", None)
    if details is None:
        return None
    if isinstance(details, dict):
        return details.get("reasoning_tokens")
    return getattr(details, "reasoning_tokens", None)


def check_reasoning() -> dict:
    if REASONING_CHECK.exists():
        saved = json.loads(REASONING_CHECK.read_text())
        if saved.get("questions") == 5 and saved.get("effort") == "medium":
            print(json.dumps(
                {key: value for key, value in saved.items() if key != "rows"}, indent=1
            ))
            return saved
    from openai import OpenAI

    from benchmark import Message, QA_INSTRUCTION
    from evals.qa_metrics import benchmark_prompt

    ladder.relay_env()
    rows = []
    grouped = sample_rows()
    client = OpenAI(
        base_url=ladder.RELAY_URL,
        api_key=os.environ["RECRAG_LLM_API_KEY"],
        timeout=120,
        max_retries=0,
    )
    try:
        for path, saved in grouped:
            context = "\n\n".join(saved["retrieval"]["passages"])
            response = client.responses.create(
                model="gpt-6-luna",
                input=[
                    Message(role="system", content=QA_INSTRUCTION).model_dump(),
                    Message(role="user", content=benchmark_prompt(context, saved["question"])).model_dump(),
                ],
                reasoning={"effort": "medium"},
                max_output_tokens=4096,
                store=False,
            )
            reasoning = output_details(response)
            rows.append({
                "cell": str(path.relative_to(ROOT)),
                "record_id": saved["record_id"],
                "answer": response.output_text,
                "reasoning_tokens": reasoning,
                "output_tokens": response.usage.output_tokens if response.usage else None,
            })
            print(saved["record_id"], "reasoning", reasoning, flush=True)
    finally:
        client.close()
    values = [row["reasoning_tokens"] or 0 for row in rows]
    report = {
        "questions": len(rows),
        "effort": "medium",
        "median_reasoning_tokens": statistics.median(values),
        "zero_reasoning": sum(value == 0 for value in values),
        "zero_share": sum(value == 0 for value in values) / len(values),
        "rows": rows,
    }
    REASONING_CHECK.write_text(json.dumps(report, indent=1) + "\n")
    write_status(
        "running",
        "5-question Relay-medium check: median reasoning tokens "
        f"{report['median_reasoning_tokens']}, zero {report['zero_reasoning']}/5",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=1))
    return report


def relay_reset_text(text: str) -> int | None:
    import re

    if "429" not in text and "cooldown" not in text and "rate_limit" not in text:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    if not match:
        return 30
    return max(5, int(match.group(1)) + 5)


def ladder_relay_reset(exc: BaseException) -> int | None:
    return relay_reset_text(str(exc))


def patch_answer_cooldown() -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice7_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(20):
            worker_gate.acquire()
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:  # noqa: BLE001 - only Relay cooldowns are retried
                seconds = ladder_relay_reset(exc)
                if seconds is None or attempt == 19:
                    raise
                with cooldown_lock:
                    cooldowns["count"] += 1
                    cooldowns["last"] = repr(exc)[:300]
                    repeated = cooldowns["count"] >= 2
                if repeated:
                    worker_gate.reduce(3)
            finally:
                worker_gate.release()
            print(f"Relay cooldown: sleeping {seconds}s before retrying the answer", flush=True)
            time.sleep(seconds)

    infer._slice7_cooldown = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.open() if line.strip())


def progress_text(plan: list[Path], current: Path | None) -> str:
    parts = []
    for path in plan:
        marker = "*" if path == current else ""
        parts.append(
            f"{path.relative_to(ROOT)}{marker} {count_lines(path / 'results.jsonl')} medium, 0 high/{count_lines(path / 'retrieval.jsonl')}"
        )
    return "; ".join(parts)


def answer() -> None:
    if not REASONING_CHECK.exists():
        raise RuntimeError("run check-reasoning first")
    report = json.loads(REASONING_CHECK.read_text())
    if report.get("questions") != 5:
        raise RuntimeError("slice7 reasoning check does not hold 5 rows")
    ladder.relay_env()
    patch_answer_cooldown()
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    from benchmark import answer_saved

    plan = [cell_dir(dataset, method) for dataset, method in cells()]
    current: list[Path | None] = [None]
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(60):
            write_status("running", "answering; " + progress_text(plan, current[0]))

    threading.Thread(target=watch, daemon=True).start()
    workers = min(int(os.environ.get("SLICE7_ANSWER_WORKERS", str(MAX_WORKERS))), MAX_WORKERS)
    worker_gate.reduce(workers)
    try:
        for path in plan:
            passes = 0
            while True:
                with cooldown_lock:
                    repeated_cooldowns = cooldowns["count"] >= 2
                if repeated_cooldowns and workers > 3:
                    workers = 3
                os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
                progress = ladder.progress_of(path)
                if progress.answered == progress.total:
                    break
                current[:] = [path]
                write_status(
                    "running",
                    f"answering {path.relative_to(ROOT)} with {workers} workers; " + progress_text(plan, path),
                )
                answer_saved(path / "retrieval.jsonl")
                progress = ladder.progress_of(path)
                if progress.answered == progress.total:
                    break
                passes += 1
                if passes >= 3:
                    raise RuntimeError(
                        f"{path.relative_to(ROOT)} stayed incomplete after 3 passes: "
                        f"{progress.answered}/{progress.total}; {progress.last_error}"
                    )
                wait = relay_reset_text(progress.last_error) or 60
                write_status(
                    "running",
                    f"retry waiting {wait}s for {path.relative_to(ROOT)}: {progress.answered}/{progress.total}",
                    progress.last_error,
                )
                time.sleep(wait)
            print(f"answered {path.relative_to(ROOT)}", flush=True)
        write_status("running", "all 6 K=20 cells answered; validating")
    except Exception as exc:  # noqa: BLE001 - status must name the failure
        write_status("failed", "slice7 answer stopped", repr(exc)[:500])
        raise
    finally:
        stop.set()


def reasoning_stats(results: list[dict]) -> dict:
    values = []
    for row in results:
        calls = (row.get("question_cost") or {}).get("calls", [])
        if row.get("answer") and calls and calls[-1].get("kind") == "responses":
            values.append(calls[-1].get("reasoning_tokens") or 0)
    return {
        "answer_reasoning_median": statistics.median(values) if values else None,
        "answer_reasoning_zero": sum(value == 0 for value in values),
        "answer_reasoning_count": len(values),
    }


def validate() -> dict:
    report = {"cells": {}, "complete": True, "effort_note": "all slice7 answer rows are Relay medium"}
    problems = []
    for dataset, method in cells():
        name = f"{dataset}/{method}/k20"
        path = cell_dir(dataset, method)
        rows = read_jsonl(path / "retrieval.jsonl")
        results = read_jsonl(path / "results.jsonl")
        result_ids = {row["record_id"] for row in results}
        retrieval_ids = {row["record_id"] for row in rows}
        summary = json.loads((path / "summary.json").read_text()) if (path / "summary.json").exists() else {}
        settings = json.loads((path / "settings.json").read_text()) if (path / "settings.json").exists() else {}
        item = {
            "answer_rows_high": 0,
            "answer_rows_medium": sum(bool(row.get("answer")) for row in results),
            "retrieval_rows": len(rows),
            "unique_retrieval_ids": len(retrieval_ids),
            "retrieval_errors": sum(bool(row.get("retrieval_error")) for row in rows),
            "wrong_passage_count": sum(len(row["retrieval"]["passages"]) != K for row in rows),
            "settings_reasoning": settings.get("llm", {}).get("reasoning_effort"),
            "result_rows": len(results),
            "unique_result_ids": len(result_ids),
            "answered_nonempty": sum(bool(row.get("answer")) for row in results),
            "missing_result_ids": len(retrieval_ids - result_ids),
            "summary_count": summary.get("count"),
            **reasoning_stats(results),
        }
        item["complete"] = (
            item["retrieval_rows"] == EXPECTED_ROWS
            and item["unique_retrieval_ids"] == EXPECTED_ROWS
            and item["retrieval_errors"] == 0
            and item["wrong_passage_count"] == 0
            and item["settings_reasoning"] == "medium"
            and item["answered_nonempty"] == EXPECTED_ROWS
            and item["result_rows"] == EXPECTED_ROWS
            and item["unique_result_ids"] == EXPECTED_ROWS
            and item["missing_result_ids"] == 0
            and item["summary_count"] == EXPECTED_ROWS
        )
        if not item["complete"]:
            problems.append(name)
        report["cells"][name] = item
    report["complete"] = not problems
    report["problems"] = problems
    with cooldown_lock:
        report["relay_cooldowns"] = cooldowns["count"]
    VALIDATION.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def run() -> None:
    copy_cells()
    check_reasoning()
    answer()
    report = validate()
    if not report["complete"]:
        write_status("failed", "validation failed", ",".join(report["problems"]))
        raise SystemExit(1)
    write_status("done", "6 HotpotQA/Natural Questions K=20 cells answered and validated")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    try:
        if command == "copy":
            copy_cells()
        elif command == "check-reasoning":
            check_reasoning()
        elif command == "answer":
            answer()
        elif command == "validate":
            validate()
        elif command == "run":
            run()
        else:
            raise SystemExit(f"unknown command {command}")
    except Exception as exc:  # noqa: BLE001 - status must name the failure
        if command != "answer":
            write_status("failed", f"slice7 {command}", repr(exc)[:500])
        raise


if __name__ == "__main__":
    main()

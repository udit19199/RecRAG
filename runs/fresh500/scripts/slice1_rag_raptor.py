"""Slice 1: Normal RAG and RAPTOR retrieval cells and answers for fresh500.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py retrieve rag
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py retrieve raptor
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py build
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py check-reasoning
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py answer --workers 6
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py validate

Retrieval uses the existing MultiHop-RAG indexes only. It embeds each new question
with the unchanged text-embedding-3-small path; no index is rebuilt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))

import ladder  # noqa: E402
import benchmark  # noqa: E402
from benchmark import (  # noqa: E402
    QUESTION_ATTEMPTS,
    FailedAttempt,
    LLMSettings,
    SavedRetrieval,
    Settings,
    method_setup,
)
from cost import measure, metering_builds  # noqa: E402
from dataset import load_multihop_rag_record  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

FRESH = ROOT / "runs/fresh500"
DATASET = "multihop_rag"
METHODS = ("rag", "raptor")
K_LEVELS = (10, 20, 50, 100)
RANKING_K = 100
SLICE_STATUS = FRESH / "status/slice1.md"
REASONING_CHECK = FRESH / "status/slice1_reasoning_check.json"
VALIDATION = FRESH / "status/slice1_validation.json"
QUESTION_IDS = json.loads((FRESH / "questions.json").read_text())["multihop_rag"]["new500"]


def record_id(index: int) -> str:
    return f"multihop-rag-{index}"


def write_status(stage: str, progress: str, error: str = "") -> None:
    SLICE_STATUS.parent.mkdir(parents=True, exist_ok=True)
    SLICE_STATUS.write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )


def ranking_path(method: str) -> Path:
    return FRESH / "retrieval" / DATASET / f"{method}_top{RANKING_K}.jsonl"


def cell_path(method: str, k: int) -> Path:
    return FRESH / "cells" / DATASET / method / f"k{k}"


def source_records(limit: int | None = None):
    return [load_multihop_rag_record(index) for index in QUESTION_IDS[:limit]]


def template_row(method: str) -> SavedRetrieval:
    return ladder.final500_rows(DATASET, method)[0]


def settings() -> Settings:
    return Settings.model_validate(tomllib.loads((ROOT / "config.toml").read_text()))


def ranking_rows(method: str) -> list[SavedRetrieval]:
    latest: dict[str, SavedRetrieval] = {}
    for row in ladder.read_jsonl(ranking_path(method)):
        latest[row.record_id] = row
    return [latest[record_id(index)] for index in QUESTION_IDS if record_id(index) in latest]


def check_existing_index(method: str, index_dir: Path) -> None:
    required = "index_store.json" if method == "rag" else "raptor_tree.json"
    if not (index_dir / required).exists():
        raise RuntimeError(f"{method} index is missing {index_dir / required}; rebuilds are forbidden")


def retrieve(method: str, limit: int | None) -> None:
    if method not in METHODS:
        raise ValueError("method must be rag or raptor")
    os.environ["RECRAG_RAPTOR_TOKEN_CAP"] = "0"
    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    template = template_row(method)
    index_dir = ladder.loc(template.index_dir)
    check_existing_index(method, index_dir)
    out = ranking_path(method)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {row.record_id for row in ladder.read_jsonl(out) if not row.retrieval_error}
    records = source_records(limit)
    write_status("running", f"{method} retrieval {len(done)}/{len(records)}")
    from rag_retrieval import retrieve as retrieve_dense
    from raptor_retrieval import retrieve as retrieve_raptor

    run_settings = settings()
    with metering_builds(run_settings.pricing), method_setup(method)(run_settings, index_dir, DATASET) as pipeline:
        for record in records:
            if record.id in done:
                continue
            started_at = datetime.now(UTC)
            failures: list[FailedAttempt] = []
            context = None
            with measure(run_settings.pricing) as cost:
                for _ in range(QUESTION_ATTEMPTS):
                    started = time.perf_counter()
                    try:
                        if method == "rag":
                            context = retrieve_dense(
                                documents=[], question=record.question, index_dir=index_dir,
                                embeddings=pipeline.embeddings, top_k=RANKING_K,
                            )
                        else:
                            context = retrieve_raptor(
                                documents=[], question=record.question, index_dir=index_dir,
                                embeddings=pipeline.embeddings, llm=pipeline.llm, top_k=RANKING_K,
                            )
                        break
                    except Exception as exc:  # noqa: BLE001 - saved as a failed question and retried on resume
                        failures.append(FailedAttempt(error=repr(exc)[:500], seconds=time.perf_counter() - started))
            row = SavedRetrieval(
                method=method,
                dataset=DATASET,
                record_id=record.id,
                question_type=record.question_type,
                question=record.question,
                canonical_answer=record.answer,
                expected_answers=record.answer_aliases(),
                supporting_sentences=record.supporting_sentences(),
                retrieval=context or template.retrieval.model_copy(update={
                    "passages": [], "scores": [], "evidence": [], "trace": [],
                    "construction_seconds": 0, "retrieval_seconds": 0,
                }),
                index_dir=index_dir,
                storage_mb=template.storage_mb,
                llm_usage=[],
                question_cost=cost,
                options=template.options.model_copy(update={"top_k": RANKING_K}),
                corpus_sha256=template.corpus_sha256,
                retrieval_error=None if context else failures[-1].error,
                failed_attempts=failures,
                started_at=started_at,
                concurrency=1,
            )
            with out.open("a") as file:
                file.write(row.model_dump_json() + "\n")
            if context is not None:
                done.add(record.id)
            write_status("running", f"{method} retrieval {len(done)}/{len(records)}; last {record.id}")
            print(f"{method} {record.id}: {len(row.retrieval.passages)} passages", flush=True)
    rows = ranking_rows(method)
    expected = len(source_records())
    failed = sum(bool(row.retrieval_error) for row in rows)
    if limit is None and (len(rows) != expected or failed):
        write_status("failed", f"{method} retrieval {len(rows)}/{expected}, {failed} failed")
        raise SystemExit(f"{ranking_path(method)}: {len(rows)}/{expected} questions, {failed} failed; resume after fixing the cause")
    if limit is None:
        write_cells(method, [RANKING_K])
        write_status("running", f"{method} top-{RANKING_K} retrieval complete; k100 cell written")


def mark_settings_high(path: Path) -> None:
    settings_path = path / "settings.json"
    data = json.loads(settings_path.read_text())
    data["llm"]["reasoning_effort"] = "high"
    settings_path.write_text(json.dumps(data, indent=2) + "\n")


def write_cells(method: str, ks: list[int] | tuple[int, ...]) -> None:
    rows = ranking_rows(method)
    if len(rows) != len(QUESTION_IDS):
        raise RuntimeError(f"{method} ranking has {len(rows)}/{len(QUESTION_IDS)} questions")
    if any(row.retrieval_error for row in rows):
        raise RuntimeError(f"{method} ranking has retrieval errors")
    for k in ks:
        cell_rows = [
            ladder.at_k(row, row.retrieval.passages[:k], row.retrieval.scores[:k], k, f"{method}_top{k}")
            for row in rows
        ]
        path = cell_path(method, k)
        ladder.write_cell(path, ladder.final500_dirs(DATASET, method)[0], cell_rows)
        if k != 20:
            mark_settings_high(path)
        shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"wrote {shown}: {len(cell_rows)} rows", flush=True)


def build() -> None:
    for method in METHODS:
        write_cells(method, K_LEVELS)
    write_status("running", "all 8 retrieval cells written")


def allow_high_reasoning_in_this_process() -> None:
    # benchmark.py still declares Literal["medium"], while fresh500/SPEC.md requires
    # Relay "high". Use a subclass only in this driver process; the value used by
    # answer_saved still comes from each cell's settings.json.
    class HighLLMSettings(LLMSettings):
        reasoning_effort: str = "medium"

    class HighSettings(Settings):
        llm: HighLLMSettings

    benchmark.Settings = HighSettings


def relay_reset_seconds(exc: BaseException) -> int | None:
    text = str(exc)
    if "429" not in text and "cooldown" not in text and "rate_limit" not in text:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    if not match:
        return 30
    return max(5, int(match.group(1)) + 5)


def patch_answer_cooldown() -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice1_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(20):
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:  # noqa: BLE001 - only Relay cooldowns are retried
                seconds = relay_reset_seconds(exc)
                if seconds is None or attempt == 19:
                    raise
                print(f"Relay cooldown: sleeping {seconds}s before retrying the answer", flush=True)
                time.sleep(seconds)

    infer._slice1_cooldown = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def check_reasoning() -> None:
    from openai import OpenAI

    from benchmark import NEWS_QA_INSTRUCTION, Message
    from evals.qa_metrics import benchmark_prompt

    ladder.relay_env()
    records = []
    for index in QUESTION_IDS:
        record = load_multihop_rag_record(index)
        if record.question_type != "null_query":
            records.append(record)
        if len(records) == 5:
            break
    client = OpenAI(
        base_url=ladder.RELAY_URL,
        api_key=os.environ["RECRAG_LLM_API_KEY"],
        timeout=settings().llm.timeout,
        max_retries=0,
    )
    rows = []
    for record in records:
        prompt = benchmark_prompt("\n\n".join(record.supporting_sentences()), record.question)
        response = client.responses.create(
            model="gpt-6-luna",
            input=[
                Message(role="system", content=NEWS_QA_INSTRUCTION).model_dump(),
                Message(role="user", content=prompt).model_dump(),
            ],
            reasoning={"effort": "high"},
            max_output_tokens=4096,
            store=False,
        )
        details = response.usage.output_tokens_details
        rows.append({
            "record_id": record.id,
            "question_type": record.question_type,
            "answer": response.output_text,
            "reasoning_tokens": details.reasoning_tokens,
            "output_tokens": response.usage.output_tokens,
        })
        print(record.id, "reasoning", details.reasoning_tokens, flush=True)
    values = [row["reasoning_tokens"] for row in rows]
    report = {
        "questions": len(rows),
        "median_reasoning_tokens": statistics.median(values),
        "zero_reasoning": sum(value == 0 for value in values),
        "zero_share": sum(value == 0 for value in values) / len(values),
        "passed": statistics.median(values) > 0 and sum(value == 0 for value in values) / len(values) < 0.1,
        "rows": rows,
    }
    REASONING_CHECK.parent.mkdir(parents=True, exist_ok=True)
    REASONING_CHECK.write_text(json.dumps(report, indent=1) + "\n")
    write_status("running", "reasoning check passed" if report["passed"] else "reasoning check failed")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if not report["passed"]:
        raise SystemExit(1)


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.open())


def answer(workers: int) -> None:
    if workers > 6:
        raise ValueError("at most 6 answer workers")
    if not REASONING_CHECK.exists() or not json.loads(REASONING_CHECK.read_text()).get("passed"):
        raise RuntimeError("run check-reasoning first and do not answer cells until it passes")
    allow_high_reasoning_in_this_process()
    patch_answer_cooldown()
    ladder.relay_env()
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    from benchmark import answer_saved

    plan = [cell_path(method, k) for k in (100, 50, 20, 10) for method in METHODS]
    current: list[Path] = []
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(60):
            if current:
                path = current[0]
                write_status(
                    "running",
                    f"answering {path.relative_to(ROOT)}: "
                    f"{count_lines(path / 'results.jsonl')}/{count_lines(path / 'retrieval.jsonl')}",
                )

    threading.Thread(target=watch, daemon=True).start()
    try:
        for path in plan:
            if not (path / "retrieval.jsonl").exists():
                write_status("failed", f"missing {path.relative_to(ROOT)}")
                raise SystemExit(f"missing {path}")
            progress = ladder.progress_of(path)
            if progress.answered == progress.total:
                continue
            current[:] = [path]
            write_status("running", f"answering {path.relative_to(ROOT)}: {progress.answered}/{progress.total}")
            answer_saved(path / "retrieval.jsonl")
            progress = ladder.progress_of(path)
            if progress.answered != progress.total:
                write_status("failed", f"{path.relative_to(ROOT)} answered {progress.answered}/{progress.total}", progress.last_error)
                raise SystemExit(1)
            write_status("running", f"answered {path.relative_to(ROOT)}: {progress.answered}/{progress.total}")
        write_status("done", "all 8 cells answered")
    except Exception as exc:
        write_status("failed", "answer command stopped", repr(exc)[:500])
        raise
    finally:
        stop.set()


def validate() -> None:
    expected_ids = [record_id(index) for index in QUESTION_IDS]
    problems: list[str] = []
    checks: dict[str, dict[str, int | bool]] = {}
    for method in METHODS:
        ranking = ranking_rows(method)
        if len(ranking) != len(expected_ids):
            problems.append(f"{method} top100: {len(ranking)}/{len(expected_ids)} rows")
        else:
            checks[f"{method}/top100"] = {
                "questions": len(ranking),
                "id_order_exact": [row.record_id for row in ranking] == expected_ids,
                "retrieval_errors": sum(bool(row.retrieval_error) for row in ranking),
                "fewer_than_100_passages": sum(len(row.retrieval.passages) < RANKING_K for row in ranking),
            }
            if checks[f"{method}/top100"]["retrieval_errors"]:
                problems.append(f"{method} top100 has retrieval errors")
        for k in K_LEVELS:
            name = f"{method}/k{k}"
            rows = ladder.read_rows(cell_path(method, k))
            by_id = {row.record_id: row for row in ranking}
            checks[name] = {
                "questions": len(rows),
                "id_order_exact": [row.record_id for row in rows] == expected_ids,
                "retrieval_errors": sum(bool(row.retrieval_error) for row in rows),
                "prefix_of_top100_exact": sum(
                    row.record_id in by_id
                    and row.retrieval.passages == by_id[row.record_id].retrieval.passages[:k]
                    and row.retrieval.scores == by_id[row.record_id].retrieval.scores[:k]
                    for row in rows
                ),
                "settings_reasoning_correct": int(
                    (cell_path(method, k) / "settings.json").exists()
                    and json.loads((cell_path(method, k) / "settings.json").read_text())["llm"]["reasoning_effort"]
                    == ("medium" if k == 20 else "high")
                ),
            }
            if len(rows) != len(expected_ids) or checks[name]["id_order_exact"] is not True:
                problems.append(f"{name}: row count or question order differs")
            if checks[name]["prefix_of_top100_exact"] != len(expected_ids):
                problems.append(f"{name}: not every row is the unchanged top-{k} prefix")
            if checks[name]["settings_reasoning_correct"] != 1:
                expected = "medium" if k == 20 else "high"
                problems.append(f"{name}: settings.json does not request Relay {expected}")
    report = {"checks": checks, "problems": problems}
    VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["retrieve", "build", "check-reasoning", "answer", "validate"])
    parser.add_argument("method", nargs="?", choices=METHODS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "retrieve":
        if not args.method:
            raise SystemExit("retrieve needs a method")
        retrieve(args.method, args.limit)
    elif args.command == "build":
        build()
    elif args.command == "check-reasoning":
        check_reasoning()
    elif args.command == "answer":
        answer(args.workers)
    else:
        validate()


if __name__ == "__main__":
    main()

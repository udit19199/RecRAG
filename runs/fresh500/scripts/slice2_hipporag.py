"""Slice 2: HippoRAG retrieval cells and answers for the fresh 500.

Usage (repo root):
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py run
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py retrieve [--limit N]
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py build
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py check-reasoning
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py answer --workers 3
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py validate
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))

import ladder
from dotenv import load_dotenv

from benchmark import (
    QUESTION_ATTEMPTS,
    FailedAttempt,
    LLMSettings,
    RetrievedContext,
    SavedRetrieval,
    Settings,
    method_setup,
)
from cost import measure, metering_builds
from dataset import load_multihop_rag_record

FRESH = ROOT / "runs/fresh500"
DATASET = "multihop_rag"
METHOD = "hipporag"
K_LEVELS = (10, 20, 50, 100)
RETRIEVAL_ORDER = (100, 50, 20, 10)
SLICE_STATUS = FRESH / "status/slice2-hipporag.md"
RUN_STATUS = FRESH / "status/slice2-run/STATUS.md"
REASONING_CHECK = FRESH / "status/slice2_reasoning_check.json"
VARIATION = FRESH / "status/slice2_k_variation.json"
VALIDATION = FRESH / "status/slice2_validation.json"
QUESTIONS = json.loads((FRESH / "questions.json").read_text())["multihop_rag"]
QUESTION_IDS = QUESTIONS["new500"]
CREDIT_MARKERS = ("credit_balance_exhausted", "insufficient_quota")
COOLDOWN_MARKERS = ("model_cooldown", "route_rate_limit_exceeded")


class FatalRetrievalError(RuntimeError):
    pass


def record_id(index: int) -> str:
    return f"multihop-rag-{index}"


def write_status(stage: str, progress: str, error: str = "") -> None:
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    SLICE_STATUS.parent.mkdir(parents=True, exist_ok=True)
    SLICE_STATUS.write_text(text)
    RUN_STATUS.parent.mkdir(parents=True, exist_ok=True)
    RUN_STATUS.write_text(text)


def ranking_path(k: int) -> Path:
    return FRESH / "retrieval" / DATASET / f"{METHOD}_top{k}.jsonl"


def cell_path(k: int) -> Path:
    return FRESH / "cells" / DATASET / METHOD / f"k{k}"


def source_records(limit: int | None = None):
    return [load_multihop_rag_record(index) for index in QUESTION_IDS[:limit]]


def template_row() -> SavedRetrieval:
    return ladder.final500_rows(DATASET, METHOD)[0]


def clone_index_dir() -> Path:
    template = template_row()
    original = ladder.loc(template.index_dir)
    clone = ROOT / "runs/budget_ladder/indexes/multihop_rag-hipporag" / original.name
    if not (clone / "index.complete").exists():
        raise RuntimeError(f"HippoRAG index clone is incomplete: {clone}")
    if (clone / "index.complete").read_text().strip() != template.corpus_sha256:
        raise RuntimeError(
            "HippoRAG index clone does not match the final500 corpus hash"
        )
    return clone


def allow_high_reasoning_in_this_process() -> None:
    LLMSettings.model_fields["reasoning_effort"].annotation = str
    LLMSettings.model_rebuild(force=True)
    Settings.model_rebuild(force=True)


def settings() -> Settings:
    allow_high_reasoning_in_this_process()
    os.environ["RECRAG_CONFIG"] = str(FRESH / "config.relay.toml")
    return Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )


def ranking_rows(k: int) -> list[SavedRetrieval]:
    latest: dict[str, SavedRetrieval] = {}
    for row in ladder.read_jsonl(ranking_path(k)):
        latest[row.record_id] = row
    return [
        latest[record_id(index)] for index in QUESTION_IDS if record_id(index) in latest
    ]


def credit_error(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in CREDIT_MARKERS)


def cooldown_error(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in COOLDOWN_MARKERS)


def relay_reset_seconds(exc_or_text: object) -> int | None:
    text = str(exc_or_text)
    lowered = text.lower()
    if (
        not cooldown_error(lowered)
        and "429" not in lowered
        and "rate_limit" not in lowered
    ):
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    if not match:
        return 30
    return max(5, int(match.group(1)) + 5)


def patch_answer_cooldown() -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice2_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(20):
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:
                seconds = relay_reset_seconds(exc)
                if seconds is None or attempt == 19:
                    raise
                print(
                    f"Relay cooldown: sleeping {seconds}s before retrying the answer",
                    flush=True,
                )
                time.sleep(seconds)

    infer._slice2_cooldown = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.open())


def row_has_degraded_rerank(row: SavedRetrieval) -> bool:
    cost = row.question_cost
    return (
        cost is not None
        and any(call.kind == "responses" for call in cost.failed_calls)
        and not any(call.kind == "responses" for call in cost.calls)
    )


def retrieve_one_k(
    k: int,
    records,
    pipeline,
    template: SavedRetrieval,
    run_settings: Settings,
    limit: int | None,
    retrieve_hippo,
) -> None:
    out = ranking_path(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    latest: dict[str, SavedRetrieval] = {}
    for row in ladder.read_jsonl(out):
        latest[row.record_id] = row
    done = {
        rid
        for rid, row in latest.items()
        if not row.retrieval_error and not row_has_degraded_rerank(row)
    }
    write_status("running", f"hipporag k{k} retrieval {len(done)}/{len(records)}")
    for record in records:
        if record.id in done:
            continue
        started_at = datetime.now(UTC)
        failures: list[FailedAttempt] = []
        context = None
        with measure(run_settings.pricing) as cost:
            attempts = 0
            cooldowns = 0
            while attempts < QUESTION_ATTEMPTS:
                started = time.perf_counter()
                try:
                    failed_before = len(cost.failed_calls)
                    context = retrieve_hippo(
                        pipeline=pipeline,
                        documents=[],
                        corpus_key=template.corpus_sha256 or "",
                        indexed_corpora=set(),
                        question=record.question,
                        top_k=k,
                    )
                    rerank_failure = next(
                        (
                            call
                            for call in cost.failed_calls[failed_before:]
                            if call.kind == "responses"
                        ),
                        None,
                    )
                    if rerank_failure is None:
                        break
                    context = None
                    error = rerank_failure.error[:500]
                    wait = relay_reset_seconds(error)
                    if wait is not None and cooldowns < 30:
                        cooldowns += 1
                        write_status(
                            "running",
                            f"Relay cooldown {wait}s during k{k} retrieval at {len(done)}/{len(records)}; last {record.id}",
                            error,
                        )
                        time.sleep(wait)
                        continue
                    failures.append(
                        FailedAttempt(error=error, seconds=rerank_failure.seconds)
                    )
                    attempts += 1
                except Exception as exc:
                    error = repr(exc)[:500]
                    if credit_error(error):
                        raise FatalRetrievalError(error) from exc
                    wait = relay_reset_seconds(error)
                    if wait is not None and cooldowns < 30:
                        cooldowns += 1
                        write_status(
                            "running",
                            f"Relay cooldown {wait}s during k{k} retrieval at {len(done)}/{len(records)}; last {record.id}",
                            error,
                        )
                        time.sleep(wait)
                        continue
                    failures.append(
                        FailedAttempt(
                            error=error, seconds=time.perf_counter() - started
                        )
                    )
                    attempts += 1
        row = SavedRetrieval(
            method=METHOD,
            dataset=DATASET,
            record_id=record.id,
            question_type=record.question_type,
            question=record.question,
            canonical_answer=record.answer,
            expected_answers=record.answer_aliases(),
            supporting_sentences=record.supporting_sentences(),
            retrieval=context
            or RetrievedContext(
                passages=[],
                scores=[],
                construction_seconds=0,
                retrieval_seconds=0,
            ),
            index_dir=pipeline_index_dir(pipeline),
            storage_mb=template.storage_mb,
            llm_usage=[],
            question_cost=cost,
            options=template.options.model_copy(update={"top_k": k}),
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
        write_status(
            "running",
            f"hipporag k{k} retrieval {len(done)}/{len(records)}; last {record.id}",
        )
        print(
            f"hipporag k{k} {record.id}: {len(row.retrieval.passages)} passages",
            flush=True,
        )
    if limit is None:
        rows = ranking_rows(k)
        expected = len(source_records())
        failed = sum(
            bool(row.retrieval_error) or row_has_degraded_rerank(row) for row in rows
        )
        if len(rows) != expected or failed:
            write_status(
                "failed",
                f"hipporag k{k} retrieval {len(rows)}/{expected}, {failed} failed",
            )
            raise SystemExit(
                f"{ranking_path(k)}: {len(rows)}/{expected} questions, {failed} failed; resume after fixing the cause"
            )


def pipeline_index_dir(pipeline) -> Path:
    return Path(pipeline.config.save_dir)


def retrieve(limit: int | None) -> None:
    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    run_settings = settings()
    template = template_row()
    index_dir = clone_index_dir()
    records = source_records(limit)
    from hipporag_retrieval import retrieve as retrieve_hippo

    ladder.patch_hipporag_memory()
    try:
        with (
            metering_builds(run_settings.pricing),
            method_setup(METHOD)(run_settings, index_dir, DATASET) as pipeline,
        ):
            for k in RETRIEVAL_ORDER:
                retrieve_one_k(
                    k, records, pipeline, template, run_settings, limit, retrieve_hippo
                )
    except FatalRetrievalError as exc:
        write_status("blocked", "hipporag retrieval stopped", str(exc))
        raise
    if limit is None:
        write_status("running", "all 4 separate HippoRAG searches complete")


def mark_settings_reasoning(path: Path, k: int) -> None:
    settings_path = path / "settings.json"
    data = json.loads(settings_path.read_text())
    data["llm"]["reasoning_effort"] = "medium" if k == 20 else "high"
    data["retrieval"]["top_k"] = k
    settings_path.write_text(json.dumps(data, indent=2) + "\n")


def write_cells(ks: list[int] | tuple[int, ...]) -> None:
    for k in ks:
        rows = ranking_rows(k)
        if len(rows) != len(QUESTION_IDS):
            raise RuntimeError(
                f"hipporag k{k} search has {len(rows)}/{len(QUESTION_IDS)} questions"
            )
        if any(row.retrieval_error for row in rows):
            raise RuntimeError(f"hipporag k{k} search has retrieval errors")
        path = cell_path(k)
        ladder.write_cell(path, ladder.final500_dirs(DATASET, METHOD)[0], rows)
        mark_settings_reasoning(path, k)
        print(f"wrote {path.relative_to(ROOT)}: {len(rows)} rows", flush=True)


def write_variation() -> dict:
    reference_rows = ranking_rows(100)
    if len(reference_rows) != len(QUESTION_IDS):
        raise RuntimeError("top-100 search is incomplete")
    reference = {row.record_id: row for row in reference_rows}
    report: dict[str, dict] = {}
    for k in K_LEVELS:
        rows = ranking_rows(k)
        entries = []
        for row in rows:
            first_k = reference[row.record_id].retrieval.passages[:k]
            entries.append(
                {
                    "record_id": row.record_id,
                    "question_type": row.question_type,
                    "same_order_as_first_k_of_top100": row.retrieval.passages
                    == first_k,
                    "same_set_as_first_k_of_top100": set(row.retrieval.passages)
                    == set(first_k),
                }
            )
        report[f"k{k}"] = {
            "questions": len(entries),
            "same_order_as_first_k_of_top100": sum(
                row["same_order_as_first_k_of_top100"] for row in entries
            ),
            "same_set_as_first_k_of_top100": sum(
                row["same_set_as_first_k_of_top100"] for row in entries
            ),
            "rows": entries,
        }
    VARIATION.parent.mkdir(parents=True, exist_ok=True)
    VARIATION.write_text(json.dumps(report, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: {key: value for key, value in part.items() if key != "rows"}
                for k, part in report.items()
            },
            indent=1,
        )
    )
    return report


def build() -> None:
    write_cells(K_LEVELS)
    write_variation()
    write_status("running", "all 4 separate-search HippoRAG cells written")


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
        prompt = benchmark_prompt(
            "\n\n".join(record.supporting_sentences()), record.question
        )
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
        rows.append(
            {
                "record_id": record.id,
                "question_type": record.question_type,
                "answer": response.output_text,
                "reasoning_tokens": details.reasoning_tokens,
                "output_tokens": response.usage.output_tokens,
            }
        )
        print(record.id, "reasoning", details.reasoning_tokens, flush=True)
    client.close()
    values = [row["reasoning_tokens"] for row in rows]
    report = {
        "questions": len(rows),
        "median_reasoning_tokens": statistics.median(values),
        "zero_reasoning": sum(value == 0 for value in values),
        "zero_share": sum(value == 0 for value in values) / len(values),
        "passed": statistics.median(values) > 0
        and sum(value == 0 for value in values) / len(values) < 0.1,
        "rows": rows,
    }
    REASONING_CHECK.parent.mkdir(parents=True, exist_ok=True)
    REASONING_CHECK.write_text(json.dumps(report, indent=1) + "\n")
    write_status(
        "running",
        "reasoning check passed" if report["passed"] else "reasoning check failed",
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if not report["passed"]:
        raise SystemExit(1)


def answer(workers: int) -> None:
    if workers > 3:
        raise ValueError("at most 3 answer workers")
    if not REASONING_CHECK.exists() or not json.loads(REASONING_CHECK.read_text()).get(
        "passed"
    ):
        raise RuntimeError(
            "run check-reasoning first and do not answer cells until it passes"
        )
    allow_high_reasoning_in_this_process()
    patch_answer_cooldown()
    ladder.relay_env()
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    from benchmark import answer_saved

    plan = [cell_path(k) for k in (100, 50, 20, 10)]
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
            cooldowns = 0
            while True:
                progress = ladder.progress_of(path)
                if progress.answered == progress.total:
                    break
                current[:] = [path]
                write_status(
                    "running",
                    f"answering {path.relative_to(ROOT)} with {workers} workers: {progress.answered}/{progress.total}",
                )
                answer_saved(path / "retrieval.jsonl")
                progress = ladder.progress_of(path)
                if progress.answered == progress.total:
                    break
                wait = relay_reset_seconds(progress.last_error)
                if wait is not None and cooldowns < 30:
                    cooldowns += 1
                    if cooldowns >= 2 and workers > 3:
                        workers = 3
                        os.environ["RECRAG_ANSWER_WORKERS"] = "3"
                    write_status(
                        "running",
                        f"Relay cooldown {wait}s before resuming {path.relative_to(ROOT)} with {workers} workers: {progress.answered}/{progress.total}",
                        progress.last_error,
                    )
                    time.sleep(wait)
                    continue
                write_status(
                    "failed",
                    f"{path.relative_to(ROOT)} answered {progress.answered}/{progress.total}",
                    progress.last_error,
                )
                raise SystemExit(1)
            write_status(
                "running",
                f"answered {path.relative_to(ROOT)}: {progress.answered}/{progress.total}",
            )
        write_status("done", "all 4 HippoRAG cells answered")
    finally:
        stop.set()


def validate() -> None:
    expected_ids = [record_id(index) for index in QUESTION_IDS]
    problems: list[str] = []
    checks: dict[str, dict] = {}
    rankings = {k: ranking_rows(k) for k in K_LEVELS}
    for k, ranking in rankings.items():
        checks[f"hipporag/top{k}_search"] = {
            "questions": len(ranking),
            "id_order_exact": [row.record_id for row in ranking] == expected_ids,
            "retrieval_errors": sum(bool(row.retrieval_error) for row in ranking),
            "degraded_rerank_failures": sum(
                row_has_degraded_rerank(row) for row in ranking
            ),
            "fewer_than_k_passages": sum(
                len(row.retrieval.passages) < k for row in ranking
            ),
        }
        if (
            len(ranking) != len(expected_ids)
            or not checks[f"hipporag/top{k}_search"]["id_order_exact"]
        ):
            problems.append(f"top{k}: row count or question order differs")
        if checks[f"hipporag/top{k}_search"]["retrieval_errors"]:
            problems.append(f"top{k}: retrieval errors")
        if checks[f"hipporag/top{k}_search"]["degraded_rerank_failures"]:
            problems.append(f"top{k}: degraded rerank rows")
    for k in K_LEVELS:
        name = f"hipporag/k{k}"
        path = cell_path(k)
        rows = ladder.read_rows(path)
        by_id = {row.record_id: row for row in rankings[k]}
        results_path = path / "results.jsonl"
        results = []
        if results_path.exists():
            from benchmark import BaselineResult

            results = [
                BaselineResult.model_validate_json(line)
                for line in results_path.read_text().splitlines()
                if line.strip()
            ]
        progress = (
            ladder.progress_of(path) if (path / "retrieval.jsonl").exists() else None
        )
        settings_reasoning = None
        settings_top_k = None
        if (path / "settings.json").exists():
            cell_settings = json.loads((path / "settings.json").read_text())
            settings_reasoning = cell_settings["llm"]["reasoning_effort"]
            settings_top_k = cell_settings["retrieval"]["top_k"]
        expected_reasoning = "medium" if k == 20 else "high"
        checks[name] = {
            "questions": len(rows),
            "id_order_exact": [row.record_id for row in rows] == expected_ids,
            "retrieval_errors": sum(bool(row.retrieval_error) for row in rows),
            "exact_separate_search": sum(
                row.record_id in by_id
                and row.retrieval.passages == by_id[row.record_id].retrieval.passages
                and row.retrieval.scores == by_id[row.record_id].retrieval.scores
                and row.options.top_k == k
                for row in rows
            ),
            "settings_reasoning": settings_reasoning,
            "settings_top_k": settings_top_k,
            "results_rows": len(results),
            "answered": progress.answered if progress else 0,
            "answer_failures": progress.failed if progress else 0,
            "summary_exists": (path / "summary.json").exists(),
        }
        if len(rows) != len(expected_ids) or not checks[name]["id_order_exact"]:
            problems.append(f"{name}: row count or question order differs")
        if checks[name]["exact_separate_search"] != len(expected_ids):
            problems.append(f"{name}: rows differ from the separate top-{k} search")
        if settings_reasoning != expected_reasoning:
            problems.append(
                f"{name}: settings.json requests {settings_reasoning}, not {expected_reasoning}"
            )
        if settings_top_k != k:
            problems.append(f"{name}: settings.json retrieval top_k is not {k}")
        if not progress or progress.answered != len(expected_ids) or progress.failed:
            problems.append(f"{name}: answers are incomplete")
    if VARIATION.exists():
        checks["hipporag/k_variation"] = json.loads(VARIATION.read_text())
    else:
        problems.append("missing k variation report")
    report = {"checks": checks, "problems": problems}
    VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(1)


def run(workers: int) -> None:
    try:
        if not REASONING_CHECK.exists() or not json.loads(
            REASONING_CHECK.read_text()
        ).get("passed"):
            check_reasoning()
        script = str(Path(__file__).resolve())
        phases = [
            [sys.executable, script, "retrieve"],
            [sys.executable, script, "build"],
            [sys.executable, script, "answer", "--workers", str(workers)],
            [sys.executable, script, "validate"],
        ]
        for phase in phases:
            subprocess.run(phase, cwd=ROOT, check=True)
        write_status(
            "done",
            "separate retrieval, variation report, answers and validation complete",
        )
    except Exception as exc:
        write_status("failed", "run stopped", repr(exc)[:500])
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=["run", "retrieve", "build", "check-reasoning", "answer", "validate"],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.command == "run":
        run(args.workers)
    elif args.command == "retrieve":
        retrieve(args.limit)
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

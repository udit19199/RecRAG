"""Slice 2: HippoRAG retrieval cells and answers for the fresh 500.

Usage (repo root):
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py run
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py retrieve [--limit N]
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py build
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py check-reasoning
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py check-k10
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py answer --workers 6
  PYTHONPATH=. .venv-hipporag/bin/python runs/fresh500/scripts/slice2_hipporag.py validate
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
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
RANKING_K = 100
SLICE_STATUS = FRESH / "status/slice2-hipporag.md"
REASONING_CHECK = FRESH / "status/slice2_reasoning_check.json"
K10_CHECK = FRESH / "status/slice2_k10_check.json"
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
    SLICE_STATUS.parent.mkdir(parents=True, exist_ok=True)
    SLICE_STATUS.write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )


def ranking_path() -> Path:
    return FRESH / "retrieval" / DATASET / f"{METHOD}_top{RANKING_K}.jsonl"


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


def ranking_rows() -> list[SavedRetrieval]:
    latest: dict[str, SavedRetrieval] = {}
    for row in ladder.read_jsonl(ranking_path()):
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


def retrieve(limit: int | None) -> None:
    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    run_settings = settings()
    template = template_row()
    index_dir = clone_index_dir()
    out = ranking_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {row.record_id for row in ladder.read_jsonl(out) if not row.retrieval_error}
    records = source_records(limit)
    write_status("running", f"hipporag retrieval {len(done)}/{len(records)}")
    from hipporag_retrieval import retrieve as retrieve_hippo

    ladder.patch_hipporag_memory()
    try:
        with (
            metering_builds(run_settings.pricing),
            method_setup(METHOD)(run_settings, index_dir, DATASET) as pipeline,
        ):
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
                            context = retrieve_hippo(
                                pipeline=pipeline,
                                documents=[],
                                corpus_key=template.corpus_sha256 or "",
                                indexed_corpora=set(),
                                question=record.question,
                                top_k=RANKING_K,
                            )
                            break
                        except Exception as exc:
                            error = repr(exc)[:500]
                            if credit_error(error):
                                raise FatalRetrievalError(error) from exc
                            wait = (
                                (reset_seconds(error) or 60)
                                if cooldown_error(error)
                                else None
                            )
                            if wait is not None and cooldowns < 30:
                                cooldowns += 1
                                write_status(
                                    "running",
                                    f"Relay cooldown {wait + 5}s during retrieval at {len(done)}/{len(records)}; last {record.id}",
                                    error,
                                )
                                time.sleep(wait + 5)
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
                write_status(
                    "running",
                    f"hipporag retrieval {len(done)}/{len(records)}; last {record.id}",
                )
                print(
                    f"hipporag {record.id}: {len(row.retrieval.passages)} passages",
                    flush=True,
                )
    except FatalRetrievalError as exc:
        write_status(
            "blocked",
            f"hipporag retrieval stopped at {len(done)}/{len(records)}",
            str(exc),
        )
        raise
    rows = ranking_rows()
    expected = len(source_records())
    failed = sum(bool(row.retrieval_error) for row in rows)
    if limit is None and (len(rows) != expected or failed):
        write_status(
            "failed", f"hipporag retrieval {len(rows)}/{expected}, {failed} failed"
        )
        raise SystemExit(
            f"{ranking_path()}: {len(rows)}/{expected} questions, {failed} failed; resume after fixing the cause"
        )
    if limit is None:
        write_cells([RANKING_K])
        write_status(
            "running", f"hipporag top-{RANKING_K} retrieval complete; k100 cell written"
        )


def mark_settings_reasoning(path: Path, k: int) -> None:
    settings_path = path / "settings.json"
    data = json.loads(settings_path.read_text())
    data["llm"]["reasoning_effort"] = "medium" if k == 20 else "high"
    settings_path.write_text(json.dumps(data, indent=2) + "\n")


def write_cells(ks: list[int] | tuple[int, ...]) -> None:
    rows = ranking_rows()
    if len(rows) != len(QUESTION_IDS):
        raise RuntimeError(
            f"hipporag ranking has {len(rows)}/{len(QUESTION_IDS)} questions"
        )
    if any(row.retrieval_error for row in rows):
        raise RuntimeError("hipporag ranking has retrieval errors")
    for k in ks:
        cell_rows = [
            ladder.at_k(
                row,
                row.retrieval.passages[:k],
                row.retrieval.scores[:k],
                k,
                f"{METHOD}_top{k}",
            )
            for row in rows
        ]
        path = cell_path(k)
        ladder.write_cell(path, ladder.final500_dirs(DATASET, METHOD)[0], cell_rows)
        mark_settings_reasoning(path, k)
        print(f"wrote {path.relative_to(ROOT)}: {len(cell_rows)} rows", flush=True)


def build() -> None:
    write_cells(K_LEVELS)
    write_status("running", "all 4 HippoRAG retrieval cells written")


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


def k10_sample_records():
    picked: list[int] = []
    for question_type in sorted(QUESTIONS["new500_by_type"]):
        picked.extend(QUESTIONS["new500_by_type"][question_type][:5])
    return [load_multihop_rag_record(index) for index in picked]


def check_k10() -> None:
    rows = {row.record_id: row for row in ranking_rows()}
    if len(rows) != len(QUESTION_IDS):
        raise RuntimeError("run full top-100 retrieval before check-k10")
    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    run_settings = settings()
    index_dir = clone_index_dir()
    from hipporag_retrieval import retrieve as retrieve_hippo

    ladder.patch_hipporag_memory()
    comparisons = []
    with (
        metering_builds(run_settings.pricing),
        method_setup(METHOD)(run_settings, index_dir, DATASET) as pipeline,
    ):
        for record in k10_sample_records():
            direct = retrieve_hippo(
                pipeline=pipeline,
                documents=[],
                corpus_key=rows[record.id].corpus_sha256 or "",
                indexed_corpora=set(),
                question=record.question,
                top_k=10,
            )
            prefix = rows[record.id].retrieval.passages[:10]
            comparisons.append(
                {
                    "record_id": record.id,
                    "question_type": record.question_type,
                    "same_order_as_native_top10": direct.passages == prefix,
                    "same_set_as_native_top10": set(direct.passages) == set(prefix),
                    "direct_passages": len(direct.passages),
                }
            )
            print(
                record.id,
                "order",
                comparisons[-1]["same_order_as_native_top10"],
                "set",
                comparisons[-1]["same_set_as_native_top10"],
                flush=True,
            )
    report = {
        "method": "native HippoRAG retrieval at top_k=10, the final500 K=10 formation",
        "questions": len(comparisons),
        "same_order": sum(row["same_order_as_native_top10"] for row in comparisons),
        "same_set": sum(row["same_set_as_native_top10"] for row in comparisons),
        "rows": comparisons,
    }
    K10_CHECK.write_text(json.dumps(report, indent=1) + "\n")
    write_status(
        "running",
        f"k10 native check: order {report['same_order']}/{len(comparisons)}, set {report['same_set']}/{len(comparisons)}",
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))


def reset_seconds(error: str) -> int | None:
    match = re.search(r"reset_seconds['\" ]*:\s*(\d+)", error)
    return int(match.group(1)) if match else None


def answer(workers: int) -> None:
    if workers > 6:
        raise ValueError("at most 6 answer workers")
    if not REASONING_CHECK.exists() or not json.loads(REASONING_CHECK.read_text()).get(
        "passed"
    ):
        raise RuntimeError(
            "run check-reasoning first and do not answer cells until it passes"
        )
    allow_high_reasoning_in_this_process()
    ladder.relay_env()
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    from benchmark import answer_saved

    plan = [cell_path(k) for k in (100, 50, 20, 10)]
    for path in plan:
        if not (path / "retrieval.jsonl").exists():
            write_status("failed", f"missing {path.relative_to(ROOT)}")
            raise SystemExit(f"missing {path}")
        cooldowns = 0
        while True:
            progress = ladder.progress_of(path)
            if progress.answered == progress.total:
                break
            write_status(
                "running",
                f"answering {path.relative_to(ROOT)}: {progress.answered}/{progress.total}",
            )
            answer_saved(path / "retrieval.jsonl")
            progress = ladder.progress_of(path)
            if progress.answered == progress.total:
                break
            wait = reset_seconds(progress.last_error)
            if wait is not None and cooldowns < 30:
                cooldowns += 1
                write_status(
                    "running",
                    f"Relay cooldown {wait + 5}s before resuming {path.relative_to(ROOT)}: {progress.answered}/{progress.total}",
                    progress.last_error,
                )
                time.sleep(wait + 5)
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


def validate() -> None:
    expected_ids = [record_id(index) for index in QUESTION_IDS]
    problems: list[str] = []
    checks: dict[str, dict] = {}
    ranking = ranking_rows()
    checks["hipporag/top100"] = {
        "questions": len(ranking),
        "id_order_exact": [row.record_id for row in ranking] == expected_ids,
        "retrieval_errors": sum(bool(row.retrieval_error) for row in ranking),
        "fewer_than_100_passages": sum(
            len(row.retrieval.passages) < RANKING_K for row in ranking
        ),
    }
    if (
        len(ranking) != len(expected_ids)
        or not checks["hipporag/top100"]["id_order_exact"]
    ):
        problems.append(
            f"top100: {len(ranking)}/{len(expected_ids)} rows or wrong question order"
        )
    if checks["hipporag/top100"]["retrieval_errors"]:
        problems.append("top100 has retrieval errors")
    by_id = {row.record_id: row for row in ranking}
    for k in K_LEVELS:
        name = f"hipporag/k{k}"
        path = cell_path(k)
        rows = ladder.read_rows(path)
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
        if (path / "settings.json").exists():
            settings_reasoning = json.loads((path / "settings.json").read_text())[
                "llm"
            ]["reasoning_effort"]
        expected_reasoning = "medium" if k == 20 else "high"
        checks[name] = {
            "questions": len(rows),
            "id_order_exact": [row.record_id for row in rows] == expected_ids,
            "retrieval_errors": sum(bool(row.retrieval_error) for row in rows),
            "prefix_of_top100_exact": sum(
                row.record_id in by_id
                and row.retrieval.passages
                == by_id[row.record_id].retrieval.passages[:k]
                and row.retrieval.scores == by_id[row.record_id].retrieval.scores[:k]
                for row in rows
            ),
            "settings_reasoning": settings_reasoning,
            "results_rows": len(results),
            "answered": progress.answered if progress else 0,
            "answer_failures": progress.failed if progress else 0,
            "summary_exists": (path / "summary.json").exists(),
        }
        if len(rows) != len(expected_ids) or not checks[name]["id_order_exact"]:
            problems.append(f"{name}: row count or question order differs")
        if checks[name]["prefix_of_top100_exact"] != len(expected_ids):
            problems.append(f"{name}: not every row is the unchanged top-{k} prefix")
        if settings_reasoning != expected_reasoning:
            problems.append(
                f"{name}: settings.json requests {settings_reasoning}, not {expected_reasoning}"
            )
        if not progress or progress.answered != len(expected_ids) or progress.failed:
            problems.append(f"{name}: answers are incomplete")
    if K10_CHECK.exists():
        checks["hipporag/k10_native_check"] = json.loads(K10_CHECK.read_text())
    budget_checks = ROOT / "runs/budget_ladder/checks.json"
    if budget_checks.exists():
        reference = json.loads(budget_checks.read_text()).get(
            "multihop_rag/hipporag/top200", {}
        )
        checks["hipporag/final500_k10_reference"] = {
            "top10_same_order_as_final500_r1": reference.get(
                "top10_same_order_as_final500_r1"
            ),
            "top10_same_set_as_final500_r1": reference.get(
                "top10_same_set_as_final500_r1"
            ),
            "questions": reference.get("questions"),
        }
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
        retrieve(None)
        build()
        if not K10_CHECK.exists():
            check_k10()
        answer(workers)
        validate()
        write_status("done", "retrieval, k10 check, answers and validation complete")
    except Exception as exc:
        write_status("failed", "run stopped", repr(exc)[:500])
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=[
            "run",
            "retrieve",
            "build",
            "check-reasoning",
            "check-k10",
            "answer",
            "validate",
        ],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "run":
        run(args.workers)
    elif args.command == "retrieve":
        retrieve(args.limit)
    elif args.command == "build":
        build()
    elif args.command == "check-reasoning":
        check_reasoning()
    elif args.command == "check-k10":
        check_k10()
    elif args.command == "answer":
        answer(args.workers)
    else:
        validate()


if __name__ == "__main__":
    main()

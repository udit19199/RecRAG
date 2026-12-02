"""Slice 1: Normal RAG and RAPTOR for the 500 fresh MultiHop-RAG questions.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py retrieve rag
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py retrieve raptor
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py check-reasoning
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py answer --workers 3 --route flex --cells raptor/k100,raptor/k50,raptor/k10,rag/k10
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice1_rag_raptor.py validate

Each K is its own retrieval call with top_k exactly K (Udit, 2 Dec 2026); no
cell is cut from another cell's ranking. Retrieval uses the existing indexes
only. New answers use reasoning effort medium everywhere. Rows already answered at Relay high are kept. Unstarted RAPTOR K=10/50/100 and Normal RAG K=10 answer on direct OpenAI flex inside a USD 1.20 slice cap; Relay-only cells wait for Relay.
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
from concurrent.futures import ThreadPoolExecutor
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
RETRIEVAL_ORDER = (100, 50, 20, 10)
SLICE_STATUS = FRESH / "status/slice1.md"
RUN_STATUS = FRESH / "status/slice1-run/STATUS.md"
REASONING_CHECK = FRESH / "status/slice1_reasoning_check.json"
VALIDATION = FRESH / "status/slice1_validation.json"
K_VARIATION = FRESH / "status/slice1_k_variation.json"
FLEX_STATUS = FRESH / "status/slice1_flex.json"
FLEX_CAP_USD = 1.20
FLEX_CELLS = [("raptor", 100), ("raptor", 50), ("raptor", 10), ("rag", 10)]
HIGH_ROW_BASELINE = {"rag/k100": 500, "rag/k50": 421}
QUESTION_IDS = json.loads((FRESH / "questions.json").read_text())["multihop_rag"]["new500"]


def record_id(index: int) -> str:
    return f"multihop-rag-{index}"


def write_status(stage: str, progress: str, error: str = "") -> None:
    reasoning = []
    for method in METHODS:
        for k in K_LEVELS:
            rows = count_lines(cell_path(method, k) / "results.jsonl")
            if rows:
                high = min(rows, HIGH_ROW_BASELINE.get(f"{method}/k{k}", 0))
                reasoning.append(f"{method}/k{k} high {high} medium {rows - high}")
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"reasoning rows: {'; '.join(reasoning) if reasoning else 'none yet'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    for path in (SLICE_STATUS, RUN_STATUS):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def cell_path(method: str, k: int) -> Path:
    return FRESH / "cells" / DATASET / method / f"k{k}"


def source_records(limit: int | None = None):
    return [load_multihop_rag_record(index) for index in QUESTION_IDS[:limit]]


def template_row(method: str) -> SavedRetrieval:
    return ladder.final500_rows(DATASET, method)[0]


def settings() -> Settings:
    return Settings.model_validate(tomllib.loads((ROOT / "config.toml").read_text()))


def write_cell_settings(method: str, k: int) -> None:
    source = ladder.final500_dirs(DATASET, method)[0] / "settings.json"
    data = json.loads(source.read_text())
    data["llm"]["reasoning_effort"] = "medium"
    data["retrieval"]["top_k"] = k
    path = cell_path(method, k)
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text(json.dumps(data, indent=2) + "\n")


def read_cell_rows(method: str, k: int) -> list[SavedRetrieval]:
    path = cell_path(method, k)
    rows = ladder.read_jsonl(path / "retrieval.jsonl")
    expected = {record_id(index) for index in QUESTION_IDS}
    for row in rows:
        if row.method != method or row.dataset != DATASET or row.options.top_k != k:
            raise RuntimeError(f"{path}/retrieval.jsonl holds a row for another method, dataset or K")
        if row.record_id not in expected:
            raise RuntimeError(f"{path}/retrieval.jsonl holds out-of-set question {row.record_id}")
    return rows


def retrieve_one(
    record,
    *,
    method: str,
    k: int,
    pipeline,
    index_dir: Path,
    template: SavedRetrieval,
    run_settings: Settings,
    workers: int,
) -> SavedRetrieval:
    from rag_retrieval import retrieve as retrieve_dense
    from raptor_retrieval import retrieve as retrieve_raptor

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
                        embeddings=pipeline.embeddings, top_k=k,
                    )
                else:
                    context = retrieve_raptor(
                        documents=[], question=record.question, index_dir=index_dir,
                        embeddings=pipeline.embeddings, llm=pipeline.llm, top_k=k,
                    )
                break
            except Exception as exc:  # noqa: BLE001 - retried once, then the run stops for inspection
                failures.append(FailedAttempt(error=repr(exc)[:500], seconds=time.perf_counter() - started))
    if context is None:
        raise RuntimeError(f"{record.id} retrieval failed: {failures[-1].error}")
    return SavedRetrieval(
        method=method,
        dataset=DATASET,
        record_id=record.id,
        question_type=record.question_type,
        question=record.question,
        canonical_answer=record.answer,
        expected_answers=record.answer_aliases(),
        supporting_sentences=record.supporting_sentences(),
        retrieval=context,
        index_dir=index_dir,
        storage_mb=template.storage_mb,
        llm_usage=[],
        question_cost=cost,
        options=template.options.model_copy(update={"top_k": k}),
        corpus_sha256=template.corpus_sha256,
        retrieval_error=None,
        failed_attempts=failures,
        started_at=started_at,
        concurrency=workers,
    )


def retrieve_k(
    method: str,
    k: int,
    *,
    pipeline,
    index_dir: Path,
    template: SavedRetrieval,
    run_settings: Settings,
    limit: int | None,
    workers: int,
) -> None:
    write_cell_settings(method, k)
    path = cell_path(method, k)
    retrieval_path = path / "retrieval.jsonl"
    rows = read_cell_rows(method, k)
    done = {row.record_id for row in rows}
    records = [record for record in source_records(limit) if record.id not in done]
    total = len(source_records(limit))
    write_status("running", f"{method} k{k} retrieval {len(done)}/{total}")

    def one(record):
        return retrieve_one(
            record, method=method, k=k, pipeline=pipeline, index_dir=index_dir,
            template=template, run_settings=run_settings, workers=workers,
        )

    def write_row(row) -> None:
        with retrieval_path.open("a") as file:
            file.write(row.model_dump_json() + "\n")
        done.add(row.record_id)
        if len(done) % 10 == 0 or len(done) == total:
            write_status("running", f"{method} k{k} retrieval {len(done)}/{total}")
        print(f"{method} k{k} {row.record_id}: {len(row.retrieval.passages)} passages", flush=True)

    if records:
        # The first call opens and caches the index before worker threads use it.
        write_row(one(records[0]))
        with ThreadPoolExecutor(workers) as pool:
            for row in pool.map(one, records[1:]):
                write_row(row)
    rows = read_cell_rows(method, k)
    by_id = {row.record_id: row for row in rows}
    expected_ids = [record_id(index) for index in QUESTION_IDS[:limit]]
    missing = [question_id for question_id in expected_ids if question_id not in by_id]
    if missing:
        write_status("failed", f"{method} k{k} retrieval missing {len(missing)} questions")
        raise RuntimeError(f"{method} k{k}: missing {len(missing)} questions")
    text = "".join(by_id[question_id].model_dump_json() + "\n" for question_id in expected_ids)
    temporary = retrieval_path.with_suffix(".tmp")
    temporary.write_text(text)
    temporary.replace(retrieval_path)
    write_status("running", f"{method} k{k} retrieval complete ({len(expected_ids)} questions)")
    print(f"COMPLETE {method} k{k}: {len(expected_ids)} questions", flush=True)


def retrieve(method: str, ks: list[int], limit: int | None, workers: int) -> None:
    if method not in METHODS:
        raise ValueError("method must be rag or raptor")
    os.environ["RECRAG_RAPTOR_TOKEN_CAP"] = "0"
    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    template = template_row(method)
    index_dir = ladder.loc(template.index_dir)
    required = "index_store.json" if method == "rag" else "raptor_tree.json"
    if not (index_dir / required).exists():
        raise RuntimeError(f"{method} index is missing {index_dir / required}; rebuilds are forbidden")
    run_settings = settings()
    try:
        with metering_builds(run_settings.pricing), method_setup(method)(run_settings, index_dir, DATASET) as pipeline:
            for k in RETRIEVAL_ORDER:
                if k in ks:
                    retrieve_k(
                        method, k, pipeline=pipeline, index_dir=index_dir, template=template,
                        run_settings=run_settings, limit=limit, workers=workers,
                    )
    except Exception as exc:
        write_status("failed", f"{method} retrieval stopped", repr(exc)[:500])
        raise
    write_status("running", f"{method} requested retrieval cells complete")


def allow_high_reasoning_in_this_process() -> None:
    # benchmark.py still declares Literal["medium"], while this run also needs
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
    state = {"answers": 0}
    lock = threading.Lock()

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(20):
            try:
                result = original(self, messages, max_output_tokens=max_output_tokens)
                with lock:
                    state["answers"] += 1
                    if state["answers"] % 25 == 0:
                        write_status("running", f"relay answers completed in this process: {state['answers']}")
                return result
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
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=1))
    if not report["passed"]:
        raise SystemExit(1)


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.open())


class FlexCapExceeded(BaseException):
    pass


def cell_name(method: str, k: int) -> str:
    return f"{method}/k{k}"


def result_rows(path: Path) -> list[dict]:
    results = path / "results.jsonl"
    if not results.exists():
        return []
    return [json.loads(line) for line in results.open() if line.strip()]


def flex_spent(cells: list[tuple[str, int]] | None = None) -> float:
    total = 0.0
    for method, k in cells or FLEX_CELLS:
        for row in result_rows(cell_path(method, k)):
            cost = row.get("question_cost") or {}
            for call in cost.get("calls", []):
                if call.get("service_tier") == "flex":
                    total += call.get("estimated_usd") or 0.0
    return total


def pending_retrieval_rows(method: str, k: int) -> list[SavedRetrieval]:
    answered = {row["record_id"] for row in result_rows(cell_path(method, k)) if row.get("answer")}
    return [row for row in read_cell_rows(method, k) if row.record_id not in answered]


def estimate_cell_flex_usd(method: str, k: int) -> float:
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    pricing = settings().pricing
    rows = pending_retrieval_rows(method, k)
    input_tokens = 0
    for row in rows:
        input_tokens += len(encoding.encode("\n\n".join(row.retrieval.passages)))
        input_tokens += len(encoding.encode(row.question)) + 150
    output_tokens = 160 * len(rows)
    list_usd = (
        input_tokens * pricing.input_per_million
        + output_tokens * pricing.output_per_million
    ) / 1_000_000
    return list_usd * 0.5


def calibrated_cell_flex_usd(method: str, k: int) -> float:
    """Estimate a pending cell from exact input tokens and observed flex rows."""
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    pricing = settings().pricing
    rows = pending_retrieval_rows(method, k)
    input_tokens = 0
    for row in rows:
        input_tokens += len(encoding.encode("\n\n".join(row.retrieval.passages)))
        input_tokens += len(encoding.encode(row.question)) + 150

    observed = []
    for observed_method, observed_k in FLEX_CELLS:
        for result in result_rows(cell_path(observed_method, observed_k)):
            for call in (result.get("question_cost") or {}).get("calls", []):
                if call.get("kind") == "responses" and call.get("service_tier") == "flex":
                    observed.append(call)
    if len(observed) >= 5:
        output_per_row = statistics.mean(call.get("output_tokens", 0) for call in observed) * 1.1
    else:
        output_per_row = 160
    uncached = 0.5 * (
        input_tokens * pricing.input_per_million
        + output_per_row * len(rows) * pricing.output_per_million
    ) / 1_000_000
    if len(observed) < 5:
        return uncached
    ratios = []
    for call in observed:
        call_uncached = 0.5 * (
            call.get("input_tokens", 0) * pricing.input_per_million
            + call.get("output_tokens", 0) * pricing.output_per_million
        ) / 1_000_000
        if call_uncached and call.get("estimated_usd") is not None:
            ratios.append(min(1.0, call["estimated_usd"] / call_uncached))
    return uncached * statistics.mean(ratios) * 1.05 if ratios else uncached


def direct_flex_env() -> None:
    for name in (
        "RECRAG_LLM_BASE_URL",
        "RECRAG_RESPONSES_BASE_URL",
        "RECRAG_CHAT_BASE_URL",
        "RECRAG_LLM_API_KEY",
    ):
        os.environ.pop(name, None)
    os.environ["RECRAG_QUESTION_SERVICE_TIER"] = "flex"
    os.environ["RECRAG_ANSWER_RESUME"] = "1"


def patch_flex_budget(start_spent: float) -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice1_flex_budget", False):
        return
    original = ResponsesLLM.infer
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    pricing = settings().pricing
    state = {"spent": start_spent, "answers": 0}
    lock = threading.Lock()

    def price(input_tokens: int, output_tokens: int) -> float:
        return 0.5 * (
            input_tokens * pricing.input_per_million
            + output_tokens * pricing.output_per_million
        ) / 1_000_000

    def infer(self, messages, *, max_output_tokens: int = 4096):
        text = "\n".join(str(message.get("content", "")) for message in messages)
        input_estimate = len(encoding.encode(text)) + 30
        output_estimate = min(max_output_tokens, 160)
        estimate = price(input_estimate, output_estimate)
        with lock:
            if state["spent"] + estimate > FLEX_CAP_USD and not state.get("cap_warned"):
                state["cap_warned"] = True
                print("flex cap estimate passed inside an already-started cell; finishing that cell", flush=True)
        result = original(self, messages, max_output_tokens=max_output_tokens)
        usage = self.usage[-1]
        actual = price(usage.prompt_tokens, usage.completion_tokens)
        with lock:
            state["spent"] += actual
            state["answers"] += 1
            if state["answers"] % 25 == 0:
                print(f"flex spent estimate ${state['spent']:.4f} of ${FLEX_CAP_USD:.2f}", flush=True)
                write_status(
                    "running",
                    f"flex answers completed in this process: {state['answers']}; "
                    f"spent estimate ${state['spent']:.4f} of ${FLEX_CAP_USD:.2f}",
                )
        return result

    infer._slice1_flex_budget = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def write_flex_status(selected: list[tuple[str, int]], overflow: list[tuple[str, int]], estimates: dict[str, float]) -> None:
    FLEX_STATUS.write_text(json.dumps({
        "cap_usd": FLEX_CAP_USD,
        "spent_usd_before_current_run": flex_spent(),
        "selected_cells": [cell_name(*cell) for cell in selected],
        "overflow_to_relay_cells": [cell_name(*cell) for cell in overflow],
        "estimated_cell_costs_usd": estimates,
    }, indent=1) + "\n")


def parse_cells(text: str | None) -> list[tuple[str, int]]:
    if not text:
        return [(method, k) for k in RETRIEVAL_ORDER for method in METHODS]
    cells = []
    for item in text.split(","):
        method, k_text = item.strip().split("/")
        k = int(k_text.removeprefix("k"))
        if method not in METHODS or k not in K_LEVELS:
            raise ValueError(f"bad cell {item!r}")
        cells.append((method, k))
    return cells


def mark_settings_medium(path: Path) -> None:
    settings_path = path / "settings.json"
    data = json.loads(settings_path.read_text())
    data["llm"]["reasoning_effort"] = "medium"
    settings_path.write_text(json.dumps(data, indent=2) + "\n")


def answer(workers: int, cells: list[tuple[str, int]], route: str = "relay") -> None:
    if workers > 3:
        raise ValueError("at most 3 answer workers")
    allow_high_reasoning_in_this_process()
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    overflow: list[tuple[str, int]] = []
    estimates: dict[str, float] = {}
    selected: list[tuple[str, int]] = []
    if route == "flex":
        direct_flex_env()
        write_flex_status(selected, overflow, estimates)
        patch_flex_budget(flex_spent())
    elif route == "relay":
        os.environ.pop("RECRAG_QUESTION_SERVICE_TIER", None)
        patch_answer_cooldown()
        ladder.relay_env()
    else:
        raise ValueError("route must be relay or flex")
    from benchmark import answer_saved

    try:
        for method, k in cells:
            path = cell_path(method, k)
            if not (path / "retrieval.jsonl").exists():
                write_status("failed", f"missing {path.relative_to(ROOT)}")
                raise SystemExit(f"missing {path}")
            progress = ladder.progress_of(path)
            if progress.answered == progress.total:
                continue
            started = count_lines(path / "results.jsonl") > 0
            if route == "flex" and not started:
                estimate = calibrated_cell_flex_usd(method, k)
                estimates[cell_name(method, k)] = round(estimate, 4)
                if flex_spent() + estimate > FLEX_CAP_USD:
                    overflow.append((method, k))
                    write_flex_status(selected, overflow, estimates)
                    write_status("waiting", f"{cell_name(method, k)} moved to Relay because it does not fit the remaining flex cap")
                    continue
            selected.append((method, k))
            if route == "flex":
                write_flex_status(selected, overflow, estimates)
            mark_settings_medium(path)
            write_status("running", f"answering {path.relative_to(ROOT)} on {route}: {progress.answered}/{progress.total}")
            answer_saved(path / "retrieval.jsonl")
            progress = ladder.progress_of(path)
            if progress.answered != progress.total:
                write_status("failed", f"{path.relative_to(ROOT)} answered {progress.answered}/{progress.total}", progress.last_error)
                raise SystemExit(1)
            write_status("running", f"answered {path.relative_to(ROOT)} on {route}: {progress.answered}/{progress.total}")
        done_cells = selected if route == "flex" else cells
        if route == "flex":
            write_flex_status(selected, overflow, estimates)
        write_status("done", f"answered {route} cells: {', '.join(f'{m}/k{k}' for m, k in done_cells)}")
    except FlexCapExceeded as exc:
        write_status("failed", "slice 1 flex cap reached", str(exc)[:500])
        raise
    except Exception as exc:
        write_status("failed", f"{route} answer command stopped", repr(exc)[:500])
        raise

def variation_report() -> dict:
    report = {}
    for method in METHODS:
        reference_rows = read_cell_rows(method, 100)
        reference = {row.record_id: row for row in reference_rows}
        for k in K_LEVELS:
            rows = read_cell_rows(method, k)
            report[f"{method}/k{k}"] = {
                "questions": len(rows),
                "same_as_first_k_of_top100": sum(
                    row.record_id in reference and row.retrieval.passages == reference[row.record_id].retrieval.passages[:k]
                    for row in rows
                ),
            }
    K_VARIATION.parent.mkdir(parents=True, exist_ok=True)
    K_VARIATION.write_text(json.dumps(report, indent=1) + "\n")
    return report


def reasoning_row_counts(name: str, answered: int) -> tuple[int, int]:
    high = min(answered, HIGH_ROW_BASELINE.get(name, 0))
    return high, answered - high


def validate() -> None:
    expected_ids = [record_id(index) for index in QUESTION_IDS]
    problems: list[str] = []
    checks: dict[str, dict[str, object]] = {}
    for method in METHODS:
        for k in K_LEVELS:
            name = f"{method}/k{k}"
            rows = read_cell_rows(method, k)
            result_path = cell_path(method, k) / "results.jsonl"
            result_rows = count_lines(result_path)
            expected_effort = "medium"
            settings_path = cell_path(method, k) / "settings.json"
            checks[name] = {
                "questions": len(rows),
                "unique_ids": len({row.record_id for row in rows}),
                "id_order_exact": [row.record_id for row in rows] == expected_ids,
                "retrieval_errors": sum(bool(row.retrieval_error) for row in rows),
                "wrong_passage_count": sum(len(row.retrieval.passages) != k for row in rows),
                "settings_reasoning_correct": int(
                    settings_path.exists()
                    and json.loads(settings_path.read_text())["llm"]["reasoning_effort"] == expected_effort
                ),
                "result_rows": result_rows,
                "answered_rows": sum(
                    bool(json.loads(line).get("answer"))
                    for line in result_path.open()
                    if line.strip()
                ) if result_path.exists() else 0,
            }
            checks[name]["high_rows"], checks[name]["medium_rows"] = reasoning_row_counts(
                name, int(checks[name]["answered_rows"])
            )
            reasoning_values = []
            if result_path.exists():
                for line in result_path.open():
                    if not line.strip():
                        continue
                    calls = (json.loads(line).get("question_cost") or {}).get("calls", [])
                    reasoning_values.extend(
                        call.get("reasoning_tokens", 0)
                        for call in calls
                        if call.get("kind") == "responses"
                    )
            checks[name]["median_reasoning_tokens"] = (
                statistics.median(reasoning_values) if reasoning_values else None
            )
            if len(rows) != len(expected_ids) or len({row.record_id for row in rows}) != len(expected_ids):
                problems.append(f"{name}: row count or unique question count differs")
            if checks[name]["id_order_exact"] is not True:
                problems.append(f"{name}: question order differs")
            if checks[name]["retrieval_errors"]:
                problems.append(f"{name}: retrieval errors present")
            if checks[name]["wrong_passage_count"]:
                problems.append(f"{name}: rows without exactly {k} passages")
            if checks[name]["settings_reasoning_correct"] != 1:
                problems.append(f"{name}: settings.json does not request reasoning {expected_effort}")
            if result_rows != len(expected_ids):
                problems.append(f"{name}: {result_rows}/{len(expected_ids)} answer rows")
    variation = variation_report() if not any("row count" in problem for problem in problems) else {}
    report = {"checks": checks, "k_variation": variation, "problems": problems}
    VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["retrieve", "check-reasoning", "answer", "validate"])
    parser.add_argument("method", nargs="?", choices=METHODS)
    parser.add_argument("--k", default=",".join(map(str, RETRIEVAL_ORDER)))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--cells", help="comma-separated rag/k100,raptor/k100 style cells")
    parser.add_argument("--route", choices=["relay", "flex"], default="relay")
    args = parser.parse_args()
    ks = [int(k) for k in args.k.split(",")]
    if any(k not in K_LEVELS for k in ks):
        raise SystemExit("k must be one or more of 10,20,50,100")
    if args.command == "retrieve":
        if not args.method:
            raise SystemExit("retrieve needs a method")
        retrieve(args.method, ks, args.limit, args.workers or 3)
    elif args.command == "check-reasoning":
        check_reasoning()
    elif args.command == "answer":
        answer(args.workers or 3, parse_cells(args.cells), args.route)
    else:
        validate()


if __name__ == "__main__":
    main()

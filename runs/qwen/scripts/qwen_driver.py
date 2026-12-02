"""Build, check and answer the Qwen saved-evidence cells (runs/qwen/SPEC.md).

Usage (repo root):
  .venv/bin/python runs/qwen/scripts/qwen_driver.py build
  .venv/bin/python runs/qwen/scripts/qwen_driver.py check-endpoint --url https://<server>.modal.direct
  .venv/bin/python runs/qwen/scripts/qwen_driver.py pilot --url https://<server>.modal.direct
  .venv/bin/python runs/qwen/scripts/qwen_driver.py answer --url https://<server>.modal.direct --workers 16
  .venv/bin/python runs/qwen/scripts/qwen_driver.py fresh500 --url https://<server>.modal.direct --workers 16
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark import (
    NEWS_QA_INSTRUCTION,
    BaselineResult,
    SavedRetrieval,
    Settings,
)
from cost import QuestionCost
from evals.qa_metrics import benchmark_prompt

RUN = ROOT / "runs/qwen"
MODEL_NAME = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
DATASET = "multihop_rag"
CELLS = ("rag_k10", "rag_k100", "graphrag_k10")
EXPECTED_QUESTIONS = 250
EXPECTED_PER_TYPE = 125
VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def read_rows(path: Path) -> list[SavedRetrieval]:
    return [
        SavedRetrieval.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def read_results(path: Path) -> list[BaselineResult]:
    results_path = path / "results.jsonl"
    if not results_path.exists():
        return []
    return [
        BaselineResult.model_validate_json(line)
        for line in results_path.read_text().splitlines()
        if line.strip()
    ]


def write_status(stage: str, progress: str, error: str = "") -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\nupdated: {now()}\n"
    )


def selected_ids(source: str) -> list[str]:
    if source == "earlier500":
        data = json.loads((ROOT / "runs/nograph/questions.json").read_text())
        indices = data["indices"]
    elif source == "fresh500":
        data = json.loads((ROOT / "runs/fresh500/questions.json").read_text())["multihop_rag"]
        indices = data["new500_by_type"]["comparison_query"] + data["new500_by_type"]["temporal_query"]
    else:
        raise ValueError(f"unknown source {source}")
    return [f"multihop-rag-{index}" for index in indices]


def source_paths(source: str) -> tuple[Path, list[Path]]:
    if source == "earlier500":
        normal = ROOT / "runs/budget_ladder/cells/multihop_rag/rag/k100"
        registry = json.loads((ROOT / "runs/final500/run_registry.json").read_text())
        agent = [Path(path) for path in registry["multihop_rag"]["graphrag"]["1"]]
    elif source == "fresh500":
        normal = ROOT / "runs/fresh500/cells/multihop_rag/rag/k100"
        agent = [ROOT / "runs/fresh500/cells/multihop_rag/graphrag/k10"]
    else:
        raise ValueError(f"unknown source {source}")
    return normal, agent


def output_dataset(source: str) -> str:
    return "multihop_rag" if source == "earlier500" else "multihop_rag_fresh500"


def cell_dir(source: str, cell: str, *, pilot: bool = False) -> Path:
    if pilot:
        return RUN / "pilot" / output_dataset(source) / cell
    return RUN / "cells" / output_dataset(source) / cell


def rows_by_id(paths: list[Path]) -> dict[str, SavedRetrieval]:
    rows: dict[str, SavedRetrieval] = {}
    for path in paths:
        retrieval = path / "retrieval.jsonl"
        if not retrieval.exists():
            raise FileNotFoundError(f"required retrieval file is missing: {rel(retrieval)}")
        for row in read_rows(retrieval):
            if row.record_id in rows:
                raise RuntimeError(f"duplicate record {row.record_id} in {rel(retrieval)}")
            rows[row.record_id] = row
    return rows


def answer_only(row: SavedRetrieval) -> SavedRetrieval:
    return row.model_copy(update={"question_cost": QuestionCost(), "llm_usage": []})


def at_k(row: SavedRetrieval, k: int, tool: str) -> SavedRetrieval:
    passages = row.retrieval.passages[:k]
    scores = row.retrieval.scores[:k]
    if len(passages) != k or len(scores) != k:
        raise RuntimeError(f"{row.record_id}: expected {k} saved passages, found {len(passages)}")
    return answer_only(row).model_copy(
        update={
            "retrieval": row.retrieval.model_copy(
                update={"passages": passages, "scores": scores, "evidence": [], "trace": [{"tool": tool}]}
            ),
            "options": row.options.model_copy(update={"top_k": k}),
        }
    )


def qwen_settings(settings_path: Path, top_k: int) -> str:
    settings = json.loads(settings_path.read_text())
    settings["llm"]["model"] = MODEL_NAME
    settings["retrieval"]["top_k"] = top_k
    settings["pricing"] = {
        "source": "Modal GPU time, not tokens: one Nvidia H100 80GB serves the model; token rates are zero",
        "verified_date": "2026-12-02",
        "llm_model": MODEL_NAME,
        "input_per_million": 0.0,
        "cached_input_per_million": 0.0,
        "cache_write_per_million": 0.0,
        "output_per_million": 0.0,
        "embedding_model": settings["pricing"]["embedding_model"],
        "embedding_per_million": 0.0,
        "modal_gpu": "Nvidia H100 80GB",
        "modal_gpu_hours": "billed by Modal while the server runs; recorded outside per-token pricing",
    }
    return json.dumps(settings, indent=1) + "\n"


def write_cell(path: Path, settings_text: str, rows: list[SavedRetrieval]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    settings_out = path / "settings.json"
    if settings_out.exists() and settings_out.read_text() != settings_text:
        raise RuntimeError(f"{rel(settings_out)} exists with other content; refusing to overwrite")
    settings_out.write_text(settings_text)
    text = "".join(row.model_dump_json() + "\n" for row in rows)
    retrieval_out = path / "retrieval.jsonl"
    if retrieval_out.exists() and retrieval_out.read_text() != text:
        raise RuntimeError(f"{rel(retrieval_out)} exists with other content; refusing to overwrite")
    retrieval_out.write_text(text)


def build_source(source: str) -> dict[str, Any]:
    ids = selected_ids(source)
    if len(ids) != EXPECTED_QUESTIONS or len(set(ids)) != EXPECTED_QUESTIONS:
        raise RuntimeError(f"{source}: expected {EXPECTED_QUESTIONS} unique question ids, found {len(ids)}")
    normal_dir, agent_dirs = source_paths(source)
    normal = rows_by_id([normal_dir])
    agent = rows_by_id(agent_dirs)
    missing_normal = [record_id for record_id in ids if record_id not in normal]
    missing_agent = [record_id for record_id in ids if record_id not in agent]
    if missing_normal or missing_agent:
        raise RuntimeError(
            f"{source}: missing {len(missing_normal)} Normal RAG and {len(missing_agent)} agent rows"
        )
    selected = [normal[record_id] for record_id in ids]
    types = {
        question_type: sum(row.question_type == question_type for row in selected)
        for question_type in ("comparison_query", "temporal_query")
    }
    if types != {"comparison_query": EXPECTED_PER_TYPE, "temporal_query": EXPECTED_PER_TYPE}:
        raise RuntimeError(f"{source}: question type counts are {types}")
    rag_settings = qwen_settings(normal_dir / "settings.json", 10)
    write_cell(
        cell_dir(source, "rag_k10"),
        rag_settings,
        [at_k(normal[record_id], 10, "rag_top10_of_saved_top100") for record_id in ids],
    )
    write_cell(
        cell_dir(source, "rag_k100"),
        qwen_settings(normal_dir / "settings.json", 100),
        [at_k(normal[record_id], 100, "rag_top100") for record_id in ids],
    )
    agent_rows = [answer_only(agent[record_id]) for record_id in ids]
    for row in agent_rows:
        if len(row.retrieval.passages) != 10:
            raise RuntimeError(f"{row.record_id}: agent sent {len(row.retrieval.passages)} passages, not 10")
    write_cell(
        cell_dir(source, "graphrag_k10"),
        qwen_settings(agent_dirs[0] / "settings.json", 10),
        agent_rows,
    )
    report = {
        "source": source,
        "questions": len(ids),
        "question_types": types,
        "cells": {
            cell: {
                "rows": len(read_rows(cell_dir(source, cell) / "retrieval.jsonl")),
                "passages": sorted(
                    {len(row.retrieval.passages) for row in read_rows(cell_dir(source, cell) / "retrieval.jsonl")}
                ),
            }
            for cell in CELLS
        },
    }
    name = "checks.json" if source == "earlier500" else f"checks_{source}.json"
    (RUN / name).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def endpoint_parts(url: str) -> tuple[str, str]:
    base = url.rstrip("/")
    if base.endswith("/v1"):
        root = base[:-3]
        openai_base = base
    else:
        root = base
        openai_base = base + "/v1"
    return root, openai_base


def prepare_env(url: str, workers: int) -> str:
    _, openai_base = endpoint_parts(url)
    os.environ["RECRAG_LLM_BASE_URL"] = openai_base
    os.environ["RECRAG_LLM_API_KEY"] = "modal-vllm"
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_CHAT_API_KEY", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    return openai_base


def health(root_url: str) -> tuple[int | None, str]:
    try:
        request = urllib.request.Request(root_url.rstrip("/") + "/health")
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, ""
    except urllib.error.HTTPError as exc:
        body = exc.read()[:200].decode(errors="replace")
        return exc.code, body
    except Exception as exc:  # noqa: BLE001 - recorded in the check artifact
        return None, repr(exc)[:300]


def wait_for_health(url: str, timeout_seconds: int = 2700) -> None:
    root, _ = endpoint_parts(url)
    deadline = time.time() + timeout_seconds
    last = ""
    while time.time() < deadline:
        status, detail = health(root)
        if status == 200:
            print("vLLM health check passed", flush=True)
            return
        state = f"{status}: {detail}"
        if state != last:
            print(f"waiting for vLLM: {state}", flush=True)
            last = state
        time.sleep(20)
    raise TimeoutError(f"vLLM health check did not pass within {timeout_seconds} seconds; last state {last}")


def error_detail(exc: Exception) -> str:
    pieces = [repr(exc)]
    response = getattr(exc, "response", None)
    if response is not None:
        pieces.append(f"status={getattr(response, 'status_code', None)}")
        try:
            pieces.append(response.text[:1000])
        except Exception as text_exc:  # noqa: BLE001
            pieces.append(f"response body unreadable: {repr(text_exc)[:100]}")
    return " | ".join(pieces)


def check_endpoint(url: str) -> dict[str, Any]:
    from openai import OpenAI

    root, openai_base = endpoint_parts(url)
    artifact: dict[str, Any] = {
        "checked_at": now(),
        "endpoint_root": root,
        "openai_base_url": openai_base,
        "model": MODEL_NAME,
        "vllm_image": VLLM_IMAGE,
    }
    try:
        wait_for_health(root)
        try:
            with urllib.request.urlopen(root.rstrip("/") + "/version", timeout=20) as response:
                artifact["version"] = json.loads(response.read().decode())
        except Exception as exc:  # noqa: BLE001
            artifact["version_error"] = repr(exc)[:300]
        client = OpenAI(base_url=openai_base, api_key="modal-vllm", timeout=300, max_retries=0)
        prompt = benchmark_prompt("The passage does not answer the question.", "Is the sky blue")
        started = time.perf_counter()
        response = client.responses.create(
            model=MODEL_NAME,
            input=[
                {"role": "system", "content": NEWS_QA_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            reasoning={"effort": "medium"},
            max_output_tokens=4096,
            store=False,
        )
        usage = response.usage
        artifact.update(
            {
                "responses_api_ok": response.status == "completed" and bool(response.output_text),
                "status": response.status,
                "output_text": response.output_text,
                "seconds": round(time.perf_counter() - started, 3),
                "usage": {
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                    "reasoning_tokens": getattr(
                        getattr(usage, "output_tokens_details", None), "reasoning_tokens", None
                    ),
                },
            }
        )
        if not artifact["responses_api_ok"]:
            artifact["error"] = f"response status {response.status}, output length {len(response.output_text or '')}"
    except Exception as exc:  # noqa: BLE001 - exact failure belongs in the artifact
        artifact["responses_api_ok"] = False
        artifact["error"] = error_detail(exc)
    (RUN / "responses_check.json").write_text(json.dumps(artifact, indent=1) + "\n")
    print(json.dumps(artifact, indent=1))
    if not artifact["responses_api_ok"]:
        raise SystemExit(1)
    return artifact


def progress_of(path: Path) -> dict[str, int | str]:
    saved = read_rows(path / "retrieval.jsonl")
    upstream_failed = {row.record_id for row in saved if row.retrieval_error}
    results = read_results(path)
    expected_ids = {row.record_id for row in saved}
    results = [row for row in results if row.record_id in expected_ids]
    failed = [row for row in results if not row.answer and row.record_id not in upstream_failed]
    processed = {row.record_id for row in results if row.answer or row.record_id in upstream_failed}
    return {
        "answered": len(processed),
        "failed": len(failed),
        "total": len(saved),
        "last_error": failed[-1].retrieval_error or "" if failed else "",
    }


def progress_text(source: str, pilot: bool = False) -> str:
    parts = []
    for cell in CELLS:
        path = cell_dir(source, cell, pilot=pilot)
        progress = progress_of(path)
        parts.append(f"{cell} {progress['answered']}/{progress['total']}")
    return "; ".join(parts)


def answer_cells(source: str, url: str, workers: int, *, pilot: bool = False) -> None:
    from benchmark import answer_saved

    prepare_env(url, workers)
    wait_for_health(url)
    paths = [cell_dir(source, cell, pilot=pilot) for cell in CELLS]
    current: list[Path] = []
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(30):
            if current:
                try:
                    write_status("running", progress_text(source, pilot))
                except Exception as exc:  # noqa: BLE001
                    write_status("running", f"answering {rel(current[0])}", repr(exc)[:200])

    write_status("running", progress_text(source, pilot))
    threading.Thread(target=watch, daemon=True).start()
    try:
        for path in paths:
            current[:] = [path]
            attempts = 0
            while True:
                answer_saved(path / "retrieval.jsonl")
                progress = progress_of(path)
                if progress["answered"] == progress["total"]:
                    break
                attempts += 1
                if attempts >= 2:
                    raise RuntimeError(
                        f"{rel(path)} stayed incomplete after one resume: "
                        f"{progress['answered']}/{progress['total']}; {progress['last_error']}"
                    )
                print(f"{rel(path)} incomplete; retrying unfinished answers once after 60s", flush=True)
                time.sleep(60)
        write_status("running", progress_text(source, pilot))
    except Exception as exc:
        stop.set()
        write_status("failed", progress_text(source, pilot), repr(exc)[:500])
        raise
    finally:
        stop.set()


def result_usage(row: BaselineResult) -> dict[str, int]:
    calls = row.question_cost.calls if row.question_cost else []
    responses = [call for call in calls if call.kind == "responses"]
    if not responses:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "reasoning_tokens": 0}
    call = responses[-1]
    return {
        "input_tokens": call.input_tokens,
        "output_tokens": call.output_tokens,
        "total_tokens": call.total_tokens if hasattr(call, "total_tokens") else call.input_tokens + call.output_tokens,
        "reasoning_tokens": call.reasoning_tokens,
    }


def build_pilot_cells(source: str) -> None:
    for cell in CELLS:
        real = cell_dir(source, cell)
        rows = read_rows(real / "retrieval.jsonl")[:5]
        write_cell(cell_dir(source, cell, pilot=True), (real / "settings.json").read_text(), rows)


def pilot(source: str, url: str) -> dict[str, Any]:
    build_pilot_cells(source)
    answer_cells(source, url, workers=5, pilot=True)
    report: dict[str, Any] = {"checked_at": now(), "source": source, "cells": {}}
    problems = []
    for cell in CELLS:
        rows = read_results(cell_dir(source, cell, pilot=True))
        usage_rows = [result_usage(row) for row in rows]
        answers = [row.answer.strip() for row in rows]
        format_ok = all(
            answer
            and "\n" not in answer
            and len(answer) <= 160
            and "<think" not in answer.lower()
            and "</think" not in answer.lower()
            for answer in answers
        )
        item = {
            "answers": len(rows),
            "non_empty": sum(bool(answer) for answer in answers),
            "format_ok": format_ok,
            "seconds_each": [round(row.answer_seconds, 3) for row in rows],
            "input_tokens_each": [usage["input_tokens"] for usage in usage_rows],
            "output_tokens_each": [usage["output_tokens"] for usage in usage_rows],
            "reasoning_tokens_each": [usage["reasoning_tokens"] for usage in usage_rows],
            "median_seconds": round(median([row.answer_seconds for row in rows]), 3) if rows else None,
            "median_input_tokens": median([usage["input_tokens"] for usage in usage_rows]) if usage_rows else None,
            "median_output_tokens": median([usage["output_tokens"] for usage in usage_rows]) if usage_rows else None,
            "median_reasoning_tokens": median([usage["reasoning_tokens"] for usage in usage_rows]) if usage_rows else None,
            "examples": [
                {"record_id": row.record_id, "answer": row.answer, "exact_match": row.exact_match}
                for row in rows[:3]
            ],
        }
        report["cells"][cell] = item
        if len(rows) != 5 or item["non_empty"] != 5 or not format_ok:
            problems.append(cell)
    report["ok"] = not problems
    report["problems"] = problems
    (RUN / "pilot.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        write_status("failed", "pilot format check failed", ", ".join(problems))
        raise SystemExit(1)
    write_status("running", "pilot passed; ready for the full run")
    return report


def validate_source(source: str) -> dict[str, Any]:
    ids = selected_ids(source)
    problems = []
    report: dict[str, Any] = {"source": source, "cells": {}, "problems": problems}
    for cell in CELLS:
        path = cell_dir(source, cell)
        item: dict[str, Any] = {}
        report["cells"][cell] = item
        if not (path / "retrieval.jsonl").exists():
            problems.append(f"{cell}: missing retrieval.jsonl")
            continue
        rows = read_rows(path / "retrieval.jsonl")
        results = read_results(path)
        expected_k = 100 if cell == "rag_k100" else 10
        item.update(
            {
                "retrieval_rows": len(rows),
                "result_rows": len(results),
                "ids_in_spec_order": [row.record_id for row in rows] == ids,
                "passage_counts": sorted({len(row.retrieval.passages) for row in rows}),
                "retrieval_errors": sum(bool(row.retrieval_error) for row in rows),
                "empty_answers": sum(not row.answer for row in results),
                "missing_exact_match": sum(row.exact_match is None for row in results),
                "missing_usage": sum(bool(row.answer) and not (row.question_cost and row.question_cost.calls) for row in results),
            }
        )
        settings = Settings.model_validate_json((path / "settings.json").read_text())
        item["settings_model"] = settings.llm.model
        if len(rows) != EXPECTED_QUESTIONS:
            problems.append(f"{cell}: {len(rows)} retrieval rows")
        if item["ids_in_spec_order"] is not True:
            problems.append(f"{cell}: question order differs from the spec")
        if item["passage_counts"] != [expected_k]:
            problems.append(f"{cell}: passage counts {item['passage_counts']}, expected [{expected_k}]")
        if item["retrieval_errors"]:
            problems.append(f"{cell}: {item['retrieval_errors']} retrieval errors")
        if len(results) != EXPECTED_QUESTIONS:
            problems.append(f"{cell}: {len(results)} result rows")
        if item["empty_answers"]:
            problems.append(f"{cell}: {item['empty_answers']} empty answers")
        if item["missing_exact_match"]:
            problems.append(f"{cell}: {item['missing_exact_match']} rows missing exact match")
        if item["missing_usage"]:
            problems.append(f"{cell}: {item['missing_usage']} answered rows missing usage")
        if settings.llm.model != MODEL_NAME:
            problems.append(f"{cell}: settings model {settings.llm.model}")
    name = "validation.json" if source == "earlier500" else f"validation_{source}.json"
    (RUN / name).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        raise RuntimeError("; ".join(problems))
    return report


def summarize_source(source: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"source": source, "summarized_at": now(), "cells": {}}
    for cell in CELLS:
        rows = read_results(cell_dir(source, cell))
        cell_summary: dict[str, Any] = {"types": {}}
        for question_type in ("comparison_query", "temporal_query"):
            group = [row for row in rows if row.question_type == question_type]
            cell_summary["types"][question_type] = {
                "questions": len(group),
                "answered": sum(bool(row.answer) for row in group),
                "exact_match_count": sum(row.exact_match == 1.0 for row in group),
                "exact_match_percent": round(100 * sum(row.exact_match == 1.0 for row in group) / len(group), 1)
                if group
                else None,
            }
        usage = [result_usage(row) for row in rows if row.answer]
        seconds = [row.answer_seconds for row in rows if row.answer]
        answers = [row.answer.strip().lower() for row in rows]
        cell_summary.update(
            {
                "questions": len(rows),
                "answered": sum(bool(row.answer) for row in rows),
                "exact_match_count": sum(row.exact_match == 1.0 for row in rows),
                "exact_match_percent": round(100 * sum(row.exact_match == 1.0 for row in rows) / len(rows), 1)
                if rows
                else None,
                "median_input_tokens": median([u["input_tokens"] for u in usage]) if usage else None,
                "median_output_tokens": median([u["output_tokens"] for u in usage]) if usage else None,
                "median_reasoning_tokens": median([u["reasoning_tokens"] for u in usage]) if usage else None,
                "mean_reasoning_tokens": round(mean([u["reasoning_tokens"] for u in usage]), 1) if usage else None,
                "median_answer_seconds": round(median(seconds), 3) if seconds else None,
                "mean_answer_seconds": round(mean(seconds), 3) if seconds else None,
                "answer_shape": {
                    "yes": sum(answer == "yes" for answer in answers),
                    "no": sum(answer == "no" for answer in answers),
                    "insufficient_information": sum(answer == "insufficient information" for answer in answers),
                    "other": sum(answer not in {"yes", "no", "insufficient information"} for answer in answers),
                },
            }
        )
        summary["cells"][cell] = cell_summary
    name = "summary.json" if source == "earlier500" else f"summary_{source}.json"
    (RUN / name).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return summary


def finish_source(source: str) -> None:
    validate_source(source)
    summarize_source(source)
    write_status("done", progress_text(source))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command",
        choices=["build", "check-endpoint", "pilot", "answer", "validate", "summarize", "fresh500"],
    )
    parser.add_argument("--source", default="earlier500", choices=["earlier500", "fresh500"])
    parser.add_argument("--url", default=os.environ.get("QWEN_MODAL_URL", ""))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command in {"check-endpoint", "pilot", "answer", "fresh500"} and not args.url:
        raise SystemExit("--url or QWEN_MODAL_URL is required")
    if args.command == "build":
        build_source(args.source)
    elif args.command == "check-endpoint":
        check_endpoint(args.url)
    elif args.command == "pilot":
        pilot(args.source, args.url)
    elif args.command == "answer":
        answer_cells(args.source, args.url, args.workers)
        finish_source(args.source)
    elif args.command == "validate":
        validate_source(args.source)
    elif args.command == "summarize":
        summarize_source(args.source)
    else:
        build_source("fresh500")
        answer_cells("fresh500", args.url, args.workers)
        finish_source("fresh500")


if __name__ == "__main__":
    main()

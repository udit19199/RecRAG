"""Build, answer, validate and summarize the expanded Qwen 1000-question cells."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import benchmark as bm
from benchmark import BaselineResult, SavedRetrieval, Settings
from cost import MeteredClient, QuestionCost, measure
from evals.qa_metrics import benchmark_prompt
from rag_retrieval import ResponsesLLM

RUN = ROOT / "runs/qwen"
CELLS = RUN / "cells/multihop_rag"
MODEL_NAME = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
MAX_MODEL_LEN = 32768
MAX_OUTPUT_TOKENS = 4096
COMP_TEMP = ("comparison_query", "temporal_query")
ALL_TYPES = ("comparison_query", "temporal_query", "inference_query", "null_query")


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def write_status(stage: str, progress: str, error: str = "") -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\nupdated: {now()}\n"
    )


def local_path(path: Path) -> Path:
    text = str(path)
    marker = "/RecRAG/"
    if marker in text:
        return ROOT / text.split(marker, 1)[1]
    return path


def registry_dirs(method: str) -> list[Path]:
    registry = json.loads((ROOT / "runs/final500/run_registry.json").read_text())["multihop_rag"]
    return [local_path(Path(path)) for path in registry[method]["1"]]


def question_indices(half: str) -> list[int]:
    if half == "earlier":
        return json.loads((ROOT / "runs/final500/questions.json").read_text())["multihop_rag"]["all500"]
    return json.loads((ROOT / "runs/fresh500/questions.json").read_text())["multihop_rag"]["new500"]


def qid(index: int) -> str:
    return f"multihop-rag-{index}"


def source_dirs(half: str, method: str, k: int) -> list[Path]:
    if half == "earlier":
        if k == 10:
            return registry_dirs(method)
        return [ROOT / f"runs/budget_ladder/cells/multihop_rag/{method}/k{k}"]
    return [ROOT / f"runs/fresh500/cells/multihop_rag/{method}/k{k}"]


def make_specs() -> list[dict[str, Any]]:
    specs = []
    for half in ("earlier", "fresh"):
        for method in ("rag", "raptor", "hipporag", "graphrag"):
            for k in (10, 100):
                types = ALL_TYPES if method in {"rag", "graphrag"} and k == 10 or method == "rag" and k == 100 else COMP_TEMP
                # Agent K=100 is comparison/temporal only; Normal RAG K=10/K=100 and agent K=10 cover all types.
                if method == "graphrag" and k == 100:
                    types = COMP_TEMP
                specs.append(
                    {
                        "name": f"{half}_{method}_k{k}",
                        "half": half,
                        "method": method,
                        "k": k,
                        "types": list(types),
                        "dirs": source_dirs(half, method, k),
                    }
                )
        for k in (20, 50):
            specs.append(
                {
                    "name": f"{half}_rag_k{k}",
                    "half": half,
                    "method": "rag",
                    "k": k,
                    "types": list(COMP_TEMP),
                    "dirs": source_dirs(half, "rag", k),
                }
            )
    order = {"rag": 0, "raptor": 1, "hipporag": 2, "graphrag": 3}
    return sorted(specs, key=lambda s: (s["half"] != "earlier", order[s["method"]], s["k"]))


def type_map(half: str) -> dict[str, str]:
    wanted = {qid(index) for index in question_indices(half)}
    found: dict[str, str] = {}
    for directory in source_dirs(half, "rag", 10):
        path = directory / "retrieval.jsonl"
        if not path.exists():
            continue
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["record_id"] in wanted:
                    found[row["record_id"]] = row["question_type"]
    return found


def desired_ids(spec: dict[str, Any]) -> list[str]:
    types = type_map(spec["half"])
    allowed = set(spec["types"])
    ids = [qid(index) for index in question_indices(spec["half"])]
    return [record_id for record_id in ids if types.get(record_id) in allowed]


def sources_ready(spec: dict[str, Any]) -> tuple[bool, str]:
    missing = [rel(path / "retrieval.jsonl") for path in spec["dirs"] if not (path / "retrieval.jsonl").exists()]
    if missing:
        return False, "missing " + ",".join(missing)
    return True, "ready"


def answer_only(row: SavedRetrieval) -> SavedRetrieval:
    return row.model_copy(update={"question_cost": QuestionCost(), "llm_usage": []})


def qwen_settings(settings_path: Path, top_k: int) -> dict[str, Any]:
    settings = json.loads(settings_path.read_text())
    settings["llm"]["model"] = MODEL_NAME
    settings["retrieval"]["top_k"] = top_k
    pricing = settings.setdefault("pricing", {})
    pricing.update(
        {
            "source": "Modal GPU time, not tokens: one Nvidia H100 80GB serves the model; token rates are zero",
            "verified_date": "2026-12-02",
            "llm_model": MODEL_NAME,
            "input_per_million": 0.0,
            "cached_input_per_million": 0.0,
            "cache_write_per_million": 0.0,
            "output_per_million": 0.0,
            "embedding_per_million": 0.0,
            "modal_gpu": "Nvidia H100 80GB",
            "modal_gpu_hours": "billed by Modal while the server runs; recorded outside per-token pricing",
        }
    )
    return settings


def build_cell(spec: dict[str, Any]) -> dict[str, Any]:
    ids = desired_ids(spec)
    wanted = set(ids)
    rows: dict[str, SavedRetrieval] = {}
    for directory in spec["dirs"]:
        retrieval = directory / "retrieval.jsonl"
        with retrieval.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = SavedRetrieval.model_validate_json(line)
                if row.record_id in wanted:
                    if row.record_id in rows:
                        raise RuntimeError(f"{spec['name']}: duplicate {row.record_id} in {rel(retrieval)}")
                    rows[row.record_id] = answer_only(row)
    missing = [record_id for record_id in ids if record_id not in rows]
    if missing:
        raise RuntimeError(f"{spec['name']}: source retrieval covers {len(rows)}/{len(ids)} questions")
    bad_passages = {
        row.record_id: len(row.retrieval.passages)
        for row in rows.values()
        if len(row.retrieval.passages) != spec["k"] or len(row.retrieval.scores) != spec["k"]
    }
    if bad_passages:
        examples = list(bad_passages.items())[:5]
        raise RuntimeError(f"{spec['name']}: {len(bad_passages)} rows do not have exactly K passages: {examples}")
    if spec["method"] == "graphrag" and spec["k"] == 100:
        wrong = [
            row.record_id
            for row in rows.values()
            if not any(step.get("tool") == "agent_r1_then_top100_fill" for step in (row.retrieval.trace or []))
        ]
        if wrong:
            raise RuntimeError(f"{spec['name']}: {len(wrong)} rows are not agent_r1_then_top100_fill")
    out = CELLS / spec["name"]
    out.mkdir(parents=True, exist_ok=True)
    settings = qwen_settings(spec["dirs"][0] / "settings.json", spec["k"])
    (out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    retrieval_out = out / "retrieval.jsonl"
    tmp = out / "retrieval.jsonl.tmp"
    with tmp.open("w") as file:
        for record_id in ids:
            file.write(rows[record_id].model_dump_json() + "\n")
    tmp.replace(retrieval_out)
    type_counts = {kind: sum(rows[record_id].question_type == kind for record_id in ids) for kind in ALL_TYPES}
    return {
        "name": spec["name"],
        "rows": len(ids),
        "types": type_counts,
        "passages": spec["k"],
        "sources": [rel(path / "retrieval.jsonl") for path in spec["dirs"]],
    }


def passage_key(passages: list[str]) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(passages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def seed_first_run(spec: dict[str, Any]) -> dict[str, int]:
    legacy_name = f"{spec['method']}_k{spec['k']}"
    if spec["half"] != "earlier" or legacy_name not in {"rag_k10", "rag_k100", "graphrag_k10"}:
        return {"seeded": 0, "matched_legacy_rows": 0}
    out = CELLS / spec["name"]
    results_out = out / "results.jsonl"
    if results_out.exists():
        return {"seeded": 0, "matched_legacy_rows": 0, "note": "results already existed"}  # type: ignore[dict-item]
    legacy = CELLS / legacy_name
    if not (legacy / "results.jsonl").exists():
        return {"seeded": 0, "matched_legacy_rows": 0}
    new_keys = {}
    with (out / "retrieval.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            new_keys[row["record_id"]] = passage_key(row["retrieval"]["passages"])
    matched = []
    with (legacy / "results.jsonl").open() as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if new_keys.get(row["record_id"]) == passage_key(row.get("retrieved_context") or []):
                matched.append(line if line.endswith("\n") else line + "\n")
    if matched:
        results_out.write_text("".join(matched))
    return {"seeded": len(matched), "matched_legacy_rows": len(matched)}


def build(selected: list[str] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {"built_at": now(), "cells": {}, "skipped": {}}
    for spec in make_specs():
        if selected and spec["name"] not in selected:
            continue
        ready, reason = sources_ready(spec)
        if not ready:
            report["skipped"][spec["name"]] = reason
            continue
        try:
            item = build_cell(spec)
            item["first_run_seed"] = seed_first_run(spec)
            report["cells"][spec["name"]] = item
        except Exception as exc:
            report["skipped"][spec["name"]] = repr(exc)[:500]
    (RUN / "build1000.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def endpoint_parts(url: str) -> tuple[str, str]:
    base = url.rstrip("/")
    return (base[:-3], base) if base.endswith("/v1") else (base, base + "/v1")


def wait_for_health(url: str, timeout_seconds: int = 2700) -> None:
    root, _ = endpoint_parts(url)
    deadline = time.time() + timeout_seconds
    last = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(root + "/health", timeout=10) as response:
                if response.status == 200:
                    print("vLLM health check passed", flush=True)
                    return
        except Exception as exc:
            detail = repr(exc)[:180]
            if detail != last:
                print(f"waiting for vLLM: {detail}", flush=True)
                last = detail
        time.sleep(10)
    raise TimeoutError("vLLM health check did not pass")


def result_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open() as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("answer") or row.get("retrieval_error"):
                done.add(row["record_id"])
    return done


def answer_one(saved: SavedRetrieval, settings: Settings, client: Any) -> BaselineResult:
    """The benchmark answer path, streaming one row instead of retaining a whole cell."""
    import tiktoken

    llm = ResponsesLLM(client, settings)
    retrieved_context = saved.retrieval.passages
    retrieval_scores = saved.retrieval.scores
    context = "\n\n".join(retrieved_context)
    prompt = benchmark_prompt(context, saved.question)
    answer_started_at = datetime.now(UTC)
    started = perf_counter()
    answer = ""
    answer_failures: list[bm.FailedAttempt] = []
    with measure(settings.pricing) as answer_cost:
        for _ in range(0 if saved.retrieval_error else bm.QUESTION_ATTEMPTS):
            attempt_started = perf_counter()
            try:
                answer = llm.infer(
                    [
                        bm.Message(role="system", content=bm.NEWS_QA_INSTRUCTION).model_dump(),
                        bm.Message(role="user", content=prompt).model_dump(),
                    ]
                )[0]
                break
            except Exception as exc:
                answer_failures.append(
                    bm.FailedAttempt(error=repr(exc)[:500], seconds=perf_counter() - attempt_started)
                )
    answer_seconds = perf_counter() - started
    question_cost = (
        QuestionCost(
            calls=saved.question_cost.calls + answer_cost.calls,
            missing_usage_calls=saved.question_cost.missing_usage_calls + answer_cost.missing_usage_calls,
            failed_calls=saved.question_cost.failed_calls + answer_cost.failed_calls,
        )
        if saved.question_cost is not None
        else None
    )
    metrics = bm.score_qa_answer(
        answer,
        list(saved.expected_answers),
        saved.canonical_answer,
        prompt,
        multihop_rag=True,
    )
    tokenizer = tiktoken.get_encoding("cl100k_base")
    return BaselineResult(
        method=saved.method,
        dataset=saved.dataset,
        record_id=saved.record_id,
        question_type=saved.question_type,
        question=saved.question,
        prompt=prompt,
        answer=answer,
        embedding_model=settings.embedding.model,
        chunk_size=bm.CHUNK_SIZE,
        chunk_overlap=bm.CHUNK_OVERLAP,
        chunk_unit="tokens",
        top_k=saved.options.top_k,
        expected_answers=list(saved.expected_answers),
        supporting_sentences=list(saved.supporting_sentences),
        retrieved_context=retrieved_context,
        retrieval_scores=retrieval_scores,
        exact_match=metrics.exact_match,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
        overlap_accuracy=metrics.overlap_accuracy,
        retrieval_accuracy=metrics.retrieval_accuracy,
        retrieved_tokens=len(tokenizer.encode(context)),
        storage_mb=saved.storage_mb,
        construction_seconds=saved.retrieval.construction_seconds,
        retrieval_seconds=saved.retrieval.retrieval_seconds,
        answer_seconds=answer_seconds,
        retrieval_and_answer_seconds=saved.retrieval.retrieval_seconds + answer_seconds,
        llm_usage=saved.llm_usage + llm.usage,
        question_cost=question_cost,
        estimated_question_cost_usd=question_cost.estimated_usd if question_cost is not None else None,
        list_question_cost_usd=question_cost.list_usd(settings.pricing) if question_cost is not None else None,
        model_seconds=question_cost.model_seconds if question_cost is not None else None,
        reasoning_steps=saved.reasoning_steps,
        options=saved.options,
        complexity=saved.complexity,
        corpus_sha256=saved.corpus_sha256,
        retrieval_error=saved.retrieval_error
        or (answer_failures[-1].error if not answer and answer_failures else None),
        failed_attempts=saved.failed_attempts + answer_failures,
        started_at=saved.started_at,
        answer_started_at=answer_started_at,
        concurrency=saved.concurrency,
    )


class CellState:
    def __init__(self, path: Path):
        self.path = path
        self.name = path.name
        self.total = sum(1 for line in (path / "retrieval.jsonl").open() if line.strip())
        self.done_ids = result_completed_ids(path / "results.jsonl")
        self.completed = len(self.done_ids)
        self.settings = Settings.model_validate_json((path / "settings.json").read_text())
        self.output = (path / "results.jsonl").open("a")
        self.stream = self.rows()
        self.finished_at = ""

    def rows(self):
        with (self.path / "retrieval.jsonl").open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = SavedRetrieval.model_validate_json(line)
                if row.record_id not in self.done_ids:
                    yield row

    def write(self, result: BaselineResult) -> None:
        self.output.write(result.model_dump_json() + "\n")
        self.output.flush()
        self.completed += 1
        if self.completed == self.total:
            self.finished_at = now()

    def close(self) -> None:
        self.output.close()


def metric_values(text: str) -> dict[str, float]:
    keys = {
        "vllm:gpu_cache_usage_perc": "kv_cache_usage",
        "vllm:num_requests_running": "requests_running",
        "vllm:num_requests_waiting": "requests_waiting",
        "vllm:prompt_tokens_total": "prompt_tokens_total",
        "vllm:generation_tokens_total": "generation_tokens_total",
        "vllm:num_preemptions_total": "preemptions_total",
    }
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        for metric, name in keys.items():
            if line.startswith(metric):
                try:
                    out[name] = float(line.rsplit(" ", 1)[1])
                except Exception:
                    pass
    return out


def sample_metrics(url: str, stop: threading.Event) -> None:
    root, _ = endpoint_parts(url)
    path = RUN / "server_metrics.jsonl"
    previous: dict[str, float] = {}
    previous_time = time.time()
    while not stop.wait(30):
        try:
            with urllib.request.urlopen(root + "/metrics", timeout=10) as response:
                values = metric_values(response.read().decode(errors="replace"))
            now_seconds = time.time()
            elapsed = max(now_seconds - previous_time, 0.001)
            for counter, rate_name in (
                ("prompt_tokens_total", "prompt_tokens_per_second"),
                ("generation_tokens_total", "generation_tokens_per_second"),
            ):
                if counter in values and counter in previous:
                    values[rate_name] = round((values[counter] - previous[counter]) / elapsed, 2)
            values["sampled_at"] = now()
            with path.open("a") as file:
                file.write(json.dumps(values) + "\n")
            previous = values
            previous_time = now_seconds
        except Exception:
            pass


def status_text(states: list[CellState]) -> str:
    return "; ".join(f"{state.name} {state.completed}/{state.total}" for state in states)


def answer(url: str, workers: int, selected: list[str]) -> None:
    from openai import OpenAI

    paths = [CELLS / name for name in selected]
    for path in paths:
        if not (path / "retrieval.jsonl").exists():
            raise FileNotFoundError(f"missing built cell {rel(path)}")
    _, openai_base = endpoint_parts(url)
    os.environ["RECRAG_LLM_BASE_URL"] = openai_base
    os.environ["RECRAG_LLM_API_KEY"] = "modal-vllm"
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    wait_for_health(url)
    states = [CellState(path) for path in paths]
    write_status("running", status_text(states))
    metrics_stop = threading.Event()
    threading.Thread(target=sample_metrics, args=(url, metrics_stop), daemon=True).start()
    started = time.time()
    failures = 0
    try:
        with OpenAI(
            timeout=600,
            max_retries=0,
            base_url=openai_base,
            api_key="modal-vllm",
            http_client=MeteredClient(timeout=600),
        ) as client, ThreadPoolExecutor(workers) as pool:
            active = deque(state for state in states if state.completed < state.total)
            pending: dict[Future, tuple[CellState, str]] = {}
            while active or pending:
                while active and len(pending) < workers:
                    state = active.popleft()
                    try:
                        row = next(state.stream)
                    except StopIteration:
                        continue
                    future = pool.submit(answer_one, row, state.settings, client)
                    pending[future] = (state, row.record_id)
                    active.append(state)
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    state, record_id = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        raise RuntimeError(f"{state.name}/{record_id} worker failed: {repr(exc)[:500]}") from exc
                    state.write(result)
                    if not result.answer and not any(
                        row_id == record_id and False for row_id in []
                    ):
                        failures += 1
                    else:
                        failures = 0
                    if state.completed % 25 == 0 or state.completed == state.total:
                        write_status("running", status_text(states))
                if failures >= 10:
                    raise RuntimeError("10 consecutive unanswered rows; stopping rather than scoring a broken server")
        finished = [state.name for state in states if state.completed == state.total]
        wave = {
            "finished_at": now(),
            "wall_seconds": round(time.time() - started, 3),
            "workers": workers,
            "cells": {
                state.name: {
                    "answered": state.completed,
                    "total": state.total,
                    "finished": state.completed == state.total,
                    "finished_at": state.finished_at,
                }
                for state in states
            },
            "finished_cells": finished,
        }
        (RUN / "last_wave.json").write_text(json.dumps(wave, indent=1) + "\n")
        write_status("running", status_text(states))
    except Exception as exc:
        write_status("failed", status_text(states), repr(exc)[:500])
        raise
    finally:
        metrics_stop.set()
        for state in states:
            state.close()


def usage_of(row: dict[str, Any]) -> dict[str, int]:
    calls = ((row.get("question_cost") or {}).get("calls") or [])
    responses = [call for call in calls if call.get("kind") == "responses"]
    if not responses:
        return {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    call = responses[-1]
    return {
        "input_tokens": call.get("input_tokens", 0),
        "output_tokens": call.get("output_tokens", 0),
        "reasoning_tokens": call.get("reasoning_tokens", 0),
    }


def iter_result_dicts(path: Path):
    if not path.exists():
        return
    with path.open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def validate_and_summarize(selected: list[str] | None = None) -> dict[str, Any]:
    names = selected or sorted(path.name for path in CELLS.iterdir() if path.name.startswith(("earlier_", "fresh_")) and path.is_dir())
    report: dict[str, Any] = {"validated_at": now(), "cells": {}, "problems": []}
    for name in names:
        path = CELLS / name
        item: dict[str, Any] = {}
        report["cells"][name] = item
        if not (path / "retrieval.jsonl").exists():
            report["problems"].append(f"{name}: missing retrieval")
            continue
        retrieval_rows = [json.loads(line) for line in (path / "retrieval.jsonl").open() if line.strip()]
        results = list(iter_result_dicts(path / "results.jsonl") or [])
        expected_ids = {row["record_id"] for row in retrieval_rows}
        result_ids = [row["record_id"] for row in results]
        item.update(
            {
                "retrieval_rows": len(retrieval_rows),
                "result_rows": len(results),
                "unique_result_ids": len(set(result_ids)),
                "empty_answers": sum(not row.get("answer") for row in results),
                "missing_exact_match": sum(row.get("exact_match") is None for row in results),
                "missing_usage": sum(bool(row.get("answer")) and not ((row.get("question_cost") or {}).get("calls")) for row in results),
                "passage_counts": sorted({len(row["retrieval"]["passages"]) for row in retrieval_rows}),
                "types": {},
            }
        )
        if len(results) != len(retrieval_rows):
            report["problems"].append(f"{name}: {len(results)}/{len(retrieval_rows)} result rows")
        if len(set(result_ids)) != len(result_ids):
            report["problems"].append(f"{name}: duplicate result ids")
        if set(result_ids) != expected_ids:
            report["problems"].append(f"{name}: result id set differs")
        if item["empty_answers"] or item["missing_exact_match"] or item["missing_usage"]:
            report["problems"].append(f"{name}: empty answers or missing fields")
        for kind in ALL_TYPES:
            group = [row for row in results if row.get("question_type") == kind]
            if not group:
                continue
            item["types"][kind] = {
                "questions": len(group),
                "answered": sum(bool(row.get("answer")) for row in group),
                "exact_match_count": sum(row.get("exact_match") == 1.0 for row in group),
                "exact_match_percent": round(100 * sum(row.get("exact_match") == 1.0 for row in group) / len(group), 1),
            }
        usages = [usage_of(row) for row in results if row.get("answer")]
        seconds = [row.get("answer_seconds", 0) for row in results if row.get("answer")]
        item.update(
            {
                "answered": sum(bool(row.get("answer")) for row in results),
                "exact_match_count": sum(row.get("exact_match") == 1.0 for row in results),
                "exact_match_percent": round(100 * sum(row.get("exact_match") == 1.0 for row in results) / len(results), 1)
                if results
                else None,
                "median_input_tokens": median([u["input_tokens"] for u in usages]) if usages else None,
                "median_output_tokens": median([u["output_tokens"] for u in usages]) if usages else None,
                "median_reasoning_tokens": median([u["reasoning_tokens"] for u in usages]) if usages else None,
                "median_answer_seconds": round(median(seconds), 3) if seconds else None,
                "mean_answer_seconds": round(mean(seconds), 3) if seconds else None,
            }
        )
    (RUN / "validation1000.json").write_text(json.dumps(report, indent=1) + "\n")
    (RUN / "summary1000.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def preflight_prompts(selected: list[str]) -> dict[str, Any]:
    """Exact-token check that every prompt plus the output budget fits max-model-len."""
    from transformers import AutoTokenizer

    exact = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    limit = MAX_MODEL_LEN - MAX_OUTPUT_TOKENS
    report: dict[str, Any] = {
        "checked_at": now(),
        "max_model_len": MAX_MODEL_LEN,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "input_limit": limit,
        "method": "exact Qwen tokenizer for every prompt, plus a 32-token allowance for chat structure",
        "cells": {},
        "ok": True,
    }
    for name in selected:
        path = CELLS / name / "retrieval.jsonl"
        max_rough = 0
        exact_rows = 0
        maximum = {"input_tokens": 0, "record_id": ""}
        over = []
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                context = "\n\n".join(row["retrieval"]["passages"])
                prompt = benchmark_prompt(context, row["question"])
                text = bm.NEWS_QA_INSTRUCTION + "\n" + prompt
                count = len(exact.encode(text, add_special_tokens=False)) + 32
                exact_rows += 1
                max_rough = max(max_rough, count)
                if count > maximum["input_tokens"]:
                    maximum = {"input_tokens": count, "record_id": row["record_id"]}
                if count > limit:
                    over.append({"record_id": row["record_id"], "input_tokens": count})
        report["cells"][name] = {
            "max_input_tokens": maximum["input_tokens"],
            "max_record_id": maximum["record_id"],
            "max_rough_cl100k_tokens": max_rough,
            "exact_tokenized_rows": exact_rows,
            "over_limit_rows": len(over),
            "over_limit_examples": over[:5],
        }
        if over:
            report["ok"] = False
    (RUN / "prompt_length_check1000.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["ok"]:
        raise SystemExit(1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "answer", "validate", "summarize", "cells", "preflight"])
    parser.add_argument("--url", default=os.environ.get("QWEN_MODAL_URL", ""))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--cells", default="")
    args = parser.parse_args()
    selected = [part for part in args.cells.split(",") if part]
    if args.command == "build":
        build(selected or None)
    elif args.command == "cells":
        print(json.dumps({spec["name"]: sources_ready(spec)[1] for spec in make_specs()}, indent=1))
    elif args.command == "answer":
        if not args.url:
            raise SystemExit("--url is required")
        if not selected:
            raise SystemExit("--cells is required")
        answer(args.url, args.workers, selected)
    elif args.command == "preflight":
        if not selected:
            raise SystemExit("--cells is required")
        preflight_prompts(selected)
    else:
        validate_and_summarize(selected or None)


if __name__ == "__main__":
    main()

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
import hashlib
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
FLEX_CHECK = FRESH / "status/slice2_flex_check.json"
FLEX_LEDGER = FRESH / "status/slice2_flex_ledger.jsonl"
FLEX_OVERFLOW = FRESH / "status/slice2_flex_overflow.json"
FLEX_MARKER = FRESH / "status/slice2_flex_started_at.txt"
FLEX_SMOKE = FRESH / "status/slice2-flex-smoke"
FLEX_CAP_USD = 0.80
FLEX_KS = (50, 10)
QUESTIONS = json.loads((FRESH / "questions.json").read_text())["multihop_rag"]
QUESTION_IDS = QUESTIONS["new500"]
CREDIT_MARKERS = ("credit_balance_exhausted", "insufficient_quota")
COOLDOWN_MARKERS = ("model_cooldown", "route_rate_limit_exceeded")


class FatalRetrievalError(RuntimeError):
    pass


def record_id(index: int) -> str:
    return f"multihop-rag-{index}"


REASONING_STATUS_SECONDS = 300
_reasoning_status_at = 0.0
_reasoning_status_text = ""


def write_status(stage: str, progress: str, error: str = "") -> None:
    global _reasoning_status_at, _reasoning_status_text
    now = time.time()
    if stage == "done" or now - _reasoning_status_at >= REASONING_STATUS_SECONDS:
        reasoning = []
        for k in K_LEVELS:
            path = cell_path(k)
            if (path / "results.jsonl").exists() and (
                path / "retrieval.jsonl"
            ).exists():
                progress_of_cell = light_progress(path)
                reasoning.append(f"k{k}: high 0, medium {progress_of_cell.answered}")
        _reasoning_status_text = (
            "reasoning rows: " + "; ".join(reasoning) + "\n" if reasoning else ""
        )
        _reasoning_status_at = now
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"{_reasoning_status_text}"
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


def flex_unavailable_error(text: str) -> bool:
    return "flex_unavailable" in text.lower()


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


def parse_ks(text: str | None) -> list[int]:
    if not text:
        return list(RETRIEVAL_ORDER)
    ks = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not ks or any(k not in K_LEVELS for k in ks):
        raise ValueError(f"bad K list {text!r}")
    return ks


def flex_env() -> None:
    load_dotenv(ROOT / ".env", override=True)
    for name in (
        "RECRAG_LLM_BASE_URL",
        "RECRAG_RESPONSES_BASE_URL",
        "RECRAG_CHAT_BASE_URL",
    ):
        os.environ.pop(name, None)
    os.environ["RECRAG_LLM_API_KEY"] = os.environ["OPENAI_API_KEY"]
    os.environ["RECRAG_QUESTION_SERVICE_TIER"] = "flex"
    os.environ["RECRAG_BUILD_SERVICE_TIER"] = "flex"


def route_env(route: str) -> None:
    if route == "flex":
        flex_env()
        return
    os.environ.pop("RECRAG_QUESTION_SERVICE_TIER", None)
    os.environ.pop("RECRAG_BUILD_SERVICE_TIER", None)
    ladder.relay_env()


def flex_started_at() -> datetime:
    if not FLEX_MARKER.exists():
        FLEX_MARKER.parent.mkdir(parents=True, exist_ok=True)
        FLEX_MARKER.write_text(datetime.now(UTC).isoformat() + "\n")
    return datetime.fromisoformat(FLEX_MARKER.read_text().strip())


def flex_response_usd(cost) -> float:
    if cost is None:
        return 0.0
    return sum(
        call.estimated_usd or 0
        for call in cost.calls
        if call.kind == "responses" and call.service_tier == "flex"
    )


def model_hash(row) -> str:
    return hashlib.sha256(row.model_dump_json().encode()).hexdigest()


def ledger_hashes() -> set[str]:
    if not FLEX_LEDGER.exists():
        return set()
    hashes = set()
    for line in FLEX_LEDGER.read_text().splitlines():
        if line.strip():
            hashes.add(json.loads(line)["row_hash"])
    return hashes


def append_flex_ledger(source: str, row, usd: float, seen: set[str]) -> None:
    if usd <= 0:
        return
    row_hash = model_hash(row)
    if row_hash in seen:
        return
    FLEX_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with FLEX_LEDGER.open("a") as file:
        file.write(
            json.dumps(
                {
                    "source": source,
                    "row_hash": row_hash,
                    "record_id": row.record_id,
                    "flex_usd": usd,
                }
            )
            + "\n"
        )
    seen.add(row_hash)


def sync_flex_ledger() -> None:
    from benchmark import BaselineResult

    seen = ledger_hashes()
    for k in FLEX_KS:
        path = ranking_path(k)
        if path.exists():
            for row in ladder.read_jsonl(path):
                append_flex_ledger(
                    f"retrieval/k{k}", row, flex_response_usd(row.question_cost), seen
                )
        retrieval_file = cell_path(k) / "retrieval.jsonl"
        results_file = cell_path(k) / "results.jsonl"
        if retrieval_file.exists() and results_file.exists():
            saved = {row.record_id: row for row in ladder.read_jsonl(retrieval_file)}
            for line in results_file.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    result = BaselineResult.model_validate_json(line)
                except ValueError:
                    continue
                saved_row = saved.get(result.record_id)
                if saved_row is None or result.question_cost is None:
                    continue
                prefix = len(saved_row.question_cost.calls)
                answer_cost = type(result.question_cost)(
                    calls=result.question_cost.calls[prefix:],
                    missing_usage_calls=0,
                    failed_calls=[],
                )
                append_flex_ledger(
                    f"answers/k{k}", result, flex_response_usd(answer_cost), seen
                )
    smoke_results = FLEX_SMOKE / "results.jsonl"
    smoke_retrieval = FLEX_SMOKE / "retrieval.jsonl"
    if smoke_results.exists() and smoke_retrieval.exists():
        saved = {row.record_id: row for row in ladder.read_jsonl(smoke_retrieval)}
        for line in smoke_results.read_text().splitlines():
            if not line.strip():
                continue
            try:
                result = BaselineResult.model_validate_json(line)
            except ValueError:
                continue
            saved_row = saved.get(result.record_id)
            if saved_row is None or result.question_cost is None:
                continue
            prefix = len(saved_row.question_cost.calls)
            answer_cost = type(result.question_cost)(
                calls=result.question_cost.calls[prefix:],
                missing_usage_calls=0,
                failed_calls=[],
            )
            append_flex_ledger(
                "answers/flex-smoke", result, flex_response_usd(answer_cost), seen
            )


def flex_spend() -> float:
    sync_flex_ledger()
    if not FLEX_LEDGER.exists():
        return 0.0
    return sum(
        json.loads(line)["flex_usd"]
        for line in FLEX_LEDGER.read_text().splitlines()
        if line.strip()
    )


def estimate_flex_cell_usd(k: int) -> float:
    retrieval_per_question = 0.00025
    answer_input_tokens = k * 240 + 150
    answer_output_tokens = 250
    answer_per_question = (
        answer_input_tokens * 0.05 + answer_output_tokens * 0.25
    ) / 1_000_000
    return len(QUESTION_IDS) * (retrieval_per_question + answer_per_question)


def record_flex_overflow(k: int, spend: float, estimate: float) -> None:
    data = json.loads(FLEX_OVERFLOW.read_text()) if FLEX_OVERFLOW.exists() else {}
    data[f"k{k}"] = {
        "spend_before_cell": spend,
        "estimated_cell_usd": estimate,
        "cap_usd": FLEX_CAP_USD,
        "decision": "run whole cell on Relay after the cooldown",
    }
    FLEX_OVERFLOW.write_text(json.dumps(data, indent=1) + "\n")


def row_has_degraded_rerank(row: SavedRetrieval) -> bool:
    cost = row.question_cost
    return (
        cost is not None
        and any(call.kind == "responses" for call in cost.failed_calls)
        and not any(call.kind == "responses" for call in cost.calls)
    )


def scan_ranking_metadata(k: int, route: str) -> dict[str, dict]:
    path = ranking_path(k)
    latest = {}
    if not path.exists():
        return latest
    cutoff = flex_started_at() if route == "flex" and FLEX_MARKER.exists() else None
    for line in iter_lines(path):
        row = json.loads(line)
        started_at = parse_time(row.get("started_at"))
        latest[row["record_id"]] = {
            "retrieval_error": bool(row.get("retrieval_error")),
            "degraded": degraded_rerank_data(row),
            "started_at": started_at,
            "route_current": route != "flex"
            or (started_at is not None and cutoff is not None and started_at >= cutoff),
        }
    return latest


def ranking_progress_state(k: int, route: str) -> tuple[int, int]:
    latest = scan_ranking_metadata(k, route)
    good = sum(
        not row["retrieval_error"] and not row["degraded"] and row["route_current"]
        for row in latest.values()
    )
    return len(latest), good


def retrieve_one_k(
    k: int,
    records,
    pipeline,
    template: SavedRetrieval,
    run_settings: Settings,
    limit: int | None,
    retrieve_hippo,
    route: str,
    max_new: int | None,
) -> None:
    out = ranking_path(k)
    out.parent.mkdir(parents=True, exist_ok=True)
    latest = scan_ranking_metadata(k, route)
    flex_cutoff = flex_started_at() if route == "flex" else None
    done = {
        rid
        for rid, row in latest.items()
        if not row["retrieval_error"]
        and not row["degraded"]
        and (
            route != "flex"
            or (
                row["started_at"] is not None
                and flex_cutoff is not None
                and row["started_at"] >= flex_cutoff
            )
        )
    }
    write_status("running", f"hipporag k{k} retrieval {len(done)}/{len(records)}")
    processed = 0
    for record in records:
        if record.id in done:
            continue
        started_at = datetime.now(UTC)
        failures: list[FailedAttempt] = []
        context = None
        with measure(run_settings.pricing) as cost:
            attempts = 0
            cooldowns = 0
            flex_waits = 0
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
                    if (
                        route == "flex"
                        and flex_unavailable_error(error)
                        and flex_waits < 5
                    ):
                        flex_waits += 1
                        wait = 60 * flex_waits
                        write_status(
                            "running",
                            f"OpenAI flex capacity wait {wait}s during k{k} retrieval at {len(done)}/{len(records)}; last {record.id}",
                            error,
                        )
                        time.sleep(wait)
                        continue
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
                    if (
                        route == "flex"
                        and flex_unavailable_error(error)
                        and flex_waits < 5
                    ):
                        flex_waits += 1
                        wait = 60 * flex_waits
                        write_status(
                            "running",
                            f"OpenAI flex capacity wait {wait}s during k{k} retrieval at {len(done)}/{len(records)}; last {record.id}",
                            error,
                        )
                        time.sleep(wait)
                        continue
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
        progress = (
            f"hipporag k{k} retrieval {len(done)}/{len(records)}; last {record.id}"
        )
        if route == "flex" and len(done) % 25 == 0:
            progress += f"; flex spend ${flex_spend():.4f}"
        write_status("running", progress)
        print(
            f"hipporag k{k} {record.id}: {len(row.retrieval.passages)} passages",
            flush=True,
        )
        processed += 1
        if max_new is not None and processed >= max_new:
            break
    if limit is None and max_new is None:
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


def retrieve_worker(
    limit: int | None, ks: list[int], route: str, max_new: int | None
) -> None:
    load_dotenv(ROOT / ".env", override=True)
    route_env(route)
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
            for k in ks:
                retrieve_one_k(
                    k,
                    records,
                    pipeline,
                    template,
                    run_settings,
                    limit,
                    retrieve_hippo,
                    route,
                    max_new,
                )
    except FatalRetrievalError as exc:
        write_status("blocked", "hipporag retrieval stopped", str(exc))
        raise
    if limit is None:
        write_status("running", f"HippoRAG retrieval worker finished for {ks}")


def retrieve(limit: int | None, ks: list[int], route: str, max_new: int | None) -> None:
    if limit is not None:
        retrieve_worker(limit, ks, route, max_new)
        return
    script = str(Path(__file__).resolve())
    batch_size = max_new or 20
    for k in ks:
        no_progress = 0
        while True:
            total, good = ranking_progress_state(k, route)
            expected = len(QUESTION_IDS)
            if total == expected and good == expected:
                break
            child(
                script,
                "retrieve-worker",
                "--ks",
                str(k),
                "--route",
                route,
                "--max-new",
                str(batch_size),
            )
            new_total, new_good = ranking_progress_state(k, route)
            if new_total == expected and new_good == expected:
                break
            if new_good <= good and new_total <= total:
                no_progress += 1
            else:
                no_progress = 0
            if no_progress >= 3:
                write_status(
                    "failed",
                    f"hipporag k{k} retrieval made no progress for 3 batches: {new_good}/{expected}",
                )
                raise SystemExit(1)
        write_status(
            "running", f"hipporag k{k} retrieval complete: {expected}/{expected}"
        )


def mark_settings_reasoning(path: Path, k: int) -> None:
    settings_path = path / "settings.json"
    data = json.loads(settings_path.read_text())
    data["llm"]["reasoning_effort"] = "medium"
    data["retrieval"]["top_k"] = k
    settings_path.write_text(json.dumps(data, indent=2) + "\n")


def latest_row_offsets(k: int) -> dict[str, int]:
    offsets = {}
    path = ranking_path(k)
    if not path.exists():
        return offsets
    pattern = re.compile(rb'"record_id"\s*:\s*"([^"]+)"')
    with path.open("rb") as file:
        while True:
            offset = file.tell()
            line = file.readline()
            if not line:
                break
            if not line.strip():
                continue
            match = pattern.search(line)
            if match:
                offsets[match.group(1).decode()] = offset
    return offsets


def iter_latest_rows_in_order(k: int):
    offsets = latest_row_offsets(k)
    with ranking_path(k).open("rb") as file:
        for index in QUESTION_IDS:
            rid = record_id(index)
            if rid not in offsets:
                continue
            file.seek(offsets[rid])
            yield json.loads(file.readline())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_cell_streaming(k: int) -> None:
    metadata = scan_ranking_metadata(k, "relay")
    if len(metadata) != len(QUESTION_IDS):
        raise RuntimeError(
            f"hipporag k{k} search has {len(metadata)}/{len(QUESTION_IDS)} questions"
        )
    if any(row["retrieval_error"] or row["degraded"] for row in metadata.values()):
        raise RuntimeError(f"hipporag k{k} search has retrieval errors")
    offsets = latest_row_offsets(k)
    path = cell_path(k)
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text(
        (ladder.final500_dirs(DATASET, METHOD)[0] / "settings.json").read_text()
    )
    temporary = path / "retrieval.jsonl.slice2tmp"
    with ranking_path(k).open("rb") as source, temporary.open("wb") as out:
        for index in QUESTION_IDS:
            rid = record_id(index)
            source.seek(offsets[rid])
            out.write(source.readline())
    target = path / "retrieval.jsonl"
    if target.exists():
        if file_sha256(target) != file_sha256(temporary):
            temporary.unlink()
            raise RuntimeError(
                f"{target.relative_to(ROOT)} exists with other content; refusing to overwrite"
            )
        temporary.unlink()
    else:
        temporary.replace(target)
    mark_settings_reasoning(path, k)
    print(f"wrote {path.relative_to(ROOT)}: {len(offsets)} rows", flush=True)


def write_cells(ks: list[int] | tuple[int, ...]) -> None:
    for k in ks:
        write_cell_streaming(k)


def passage_order_hash(passages: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(passages, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def passage_set_hash(passages: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(sorted(passages), ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def write_variation() -> dict:
    if len(scan_ranking_metadata(100, "relay")) != len(QUESTION_IDS):
        print("top-100 search is incomplete; skipping the variation report")
        return {}
    reference = {}
    for row in iter_latest_rows_in_order(100):
        passages = row["retrieval"]["passages"]
        reference[row["record_id"]] = {
            k: {
                "order": passage_order_hash(passages[:k]),
                "set": passage_set_hash(passages[:k]),
            }
            for k in K_LEVELS
        }
    if len(reference) != len(QUESTION_IDS):
        print("top-100 search is incomplete; skipping the variation report")
        return {}
    report: dict[str, dict] = {}
    for k in K_LEVELS:
        entries = []
        for row in iter_latest_rows_in_order(k):
            passages = row["retrieval"]["passages"]
            expected = reference[row["record_id"]][k]
            entries.append(
                {
                    "record_id": row["record_id"],
                    "question_type": row["question_type"],
                    "same_order_as_first_k_of_top100": passage_order_hash(passages)
                    == expected["order"],
                    "same_set_as_first_k_of_top100": passage_set_hash(passages)
                    == expected["set"],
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


def build(ks: list[int]) -> None:
    write_cells(ks)
    write_variation()
    write_status("running", f"separate-search HippoRAG cells written for {ks}")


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
            reasoning={"effort": "medium"},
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


def iter_lines(path: Path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield line


def upstream_failed_ids(path: Path) -> set[str]:
    failed = set()
    for line in iter_lines(path / "retrieval.jsonl"):
        row = json.loads(line)
        if row.get("retrieval_error"):
            failed.add(row["record_id"])
    return failed


def compact_results(path: Path) -> set[str]:
    results_path = path / "results.jsonl"
    if not results_path.exists():
        return set()
    upstream_failed = upstream_failed_ids(path)
    kept = set()
    temporary = path / "results.jsonl.slice2tmp"
    with temporary.open("w", encoding="utf-8") as out:
        for line in iter_lines(results_path):
            row = json.loads(line)
            record_id = row["record_id"]
            if (
                row.get("answer") or record_id in upstream_failed
            ) and record_id not in kept:
                out.write(line if line.endswith("\n") else line + "\n")
                kept.add(record_id)
    temporary.replace(results_path)
    return kept


def light_progress(path: Path) -> ladder.Progress:
    upstream_failed = upstream_failed_ids(path)
    answered = set()
    failed = []
    results_path = path / "results.jsonl"
    if results_path.exists():
        for line in iter_lines(results_path):
            row = json.loads(line)
            record_id = row["record_id"]
            if row.get("answer") or record_id in upstream_failed:
                answered.add(record_id)
            elif record_id not in upstream_failed:
                failed.append(row)
    total = count_lines(path / "retrieval.jsonl")
    return ladder.Progress(
        answered=len(answered),
        failed=len(failed),
        total=total,
        last_error=(failed[-1].get("retrieval_error") or "") if failed else "",
    )


def pending_retrieval_batches(path: Path, done: set[str], batch_size: int):
    batch = []
    for line in iter_lines(path / "retrieval.jsonl"):
        record_id = json.loads(line)["record_id"]
        if record_id in done:
            continue
        batch.append(line if line.endswith("\n") else line + "\n")
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def append_batch_results(path: Path, batch_dir: Path) -> None:
    batch_results = batch_dir / "results.jsonl"
    if not batch_results.exists():
        return
    with (path / "results.jsonl").open("a", encoding="utf-8") as out:
        for line in iter_lines(batch_results):
            out.write(line if line.endswith("\n") else line + "\n")


def write_streaming_summary(path: Path) -> None:
    count = 0
    first = None
    metric_sums = {}
    metric_counts = {}
    construction_total = 0.0
    retrieval_seconds_total = 0.0
    answer_seconds_total = 0.0
    retrieved_tokens_total = 0.0
    retrieval_answer_seconds_total = 0.0
    cost_total = 0.0
    cost_missing = False
    category_counts = {}
    category_accuracy_sums = {}
    category_accuracy_counts = {}
    metric_names = (
        "precision",
        "recall",
        "f1",
        "exact_match",
        "overlap_accuracy",
        "retrieval_accuracy",
    )
    for line in iter_lines(path / "results.jsonl"):
        row = json.loads(line)
        if first is None:
            first = row
        count += 1
        for name in metric_names:
            value = row.get(name)
            if value is not None:
                metric_sums[name] = metric_sums.get(name, 0.0) + value
                metric_counts[name] = metric_counts.get(name, 0) + 1
        construction_total += row.get("construction_seconds") or 0
        retrieval_seconds_total += row.get("retrieval_seconds") or 0
        answer_seconds_total += row.get("answer_seconds") or 0
        retrieved_tokens_total += row.get("retrieved_tokens") or 0
        retrieval_answer_seconds_total += row.get("retrieval_and_answer_seconds") or 0
        cost = row.get("estimated_question_cost_usd")
        if cost is None:
            cost_missing = True
        else:
            cost_total += cost
        question_type = row.get("question_type")
        if question_type:
            category_counts[question_type] = category_counts.get(question_type, 0) + 1
            accuracy = row.get("overlap_accuracy")
            if accuracy is not None:
                category_accuracy_sums[question_type] = (
                    category_accuracy_sums.get(question_type, 0.0) + accuracy
                )
                category_accuracy_counts[question_type] = (
                    category_accuracy_counts.get(question_type, 0) + 1
                )
    if first is None:
        return

    def mean_metric(name: str) -> float | None:
        if not metric_counts.get(name):
            return None
        return metric_sums[name] / metric_counts[name]

    categories = [
        {
            "question_type": question_type,
            "count": category_counts[question_type],
            "accuracy": (
                category_accuracy_sums[question_type]
                / category_accuracy_counts[question_type]
                if category_accuracy_counts.get(question_type)
                else None
            ),
            "complexity": None,
        }
        for question_type in sorted(category_counts)
    ]
    summary = {
        "method": first["method"],
        "dataset": first["dataset"],
        "count": count,
        "precision": mean_metric("precision"),
        "recall": mean_metric("recall"),
        "f1": mean_metric("f1"),
        "exact_match": mean_metric("exact_match"),
        "overlap_accuracy": mean_metric("overlap_accuracy"),
        "retrieval_accuracy": mean_metric("retrieval_accuracy"),
        "total_construction_seconds": construction_total,
        "mean_retrieval_seconds": retrieval_seconds_total / count,
        "mean_answer_seconds": answer_seconds_total / count,
        "mean_retrieved_tokens": retrieved_tokens_total / count,
        "total_storage_mb": first.get("storage_mb") or 0,
        "categories": categories,
        "total_question_cost_usd": None if cost_missing else cost_total,
        "mean_question_cost_usd": None if cost_missing else cost_total / count,
        "mean_retrieval_and_answer_seconds": retrieval_answer_seconds_total / count,
        "options": first.get("options") or {},
        "novelqa_categories": [],
    }
    (path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def answer_batch(batch_dir: Path, route: str, workers: int) -> None:
    allow_high_reasoning_in_this_process()
    patch_answer_cooldown()
    route_env(route)
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    from benchmark import answer_saved

    answer_saved(batch_dir / "retrieval.jsonl")


def answer_cell_in_batches(path: Path, workers: int, route: str) -> None:
    if route == "flex":
        sync_flex_ledger()
    done = compact_results(path)
    batch_dir = FRESH / "status/slice2-run/answer-batch"
    batch_dir.mkdir(parents=True, exist_ok=True)
    (batch_dir / "settings.json").write_text((path / "settings.json").read_text())
    script = str(Path(__file__).resolve())
    for number, batch in enumerate(pending_retrieval_batches(path, done, 25), start=1):
        with (batch_dir / "retrieval.jsonl").open("w", encoding="utf-8") as file:
            file.writelines(batch)
        (batch_dir / "results.jsonl").write_text("")
        write_status(
            "running",
            f"answering {path.relative_to(ROOT)} batch {number}: {len(done)}/{count_lines(path / 'retrieval.jsonl')} done"
            + (f"; flex spend ${flex_spend():.4f}" if route == "flex" else ""),
        )
        child(
            script,
            "answer-batch",
            "--batch-dir",
            str(batch_dir),
            "--route",
            route,
            "--workers",
            str(workers),
        )
        append_batch_results(path, batch_dir)
        batch_results = batch_dir / "results.jsonl"
        if batch_results.exists():
            for line in iter_lines(batch_results):
                row = json.loads(line)
                if row.get("answer"):
                    done.add(row["record_id"])
        if route == "flex":
            sync_flex_ledger()
    write_streaming_summary(path)


def check_flex(smoke_k: int) -> None:
    if FLEX_CHECK.exists() and json.loads(FLEX_CHECK.read_text()).get("passed"):
        print(json.dumps(json.loads(FLEX_CHECK.read_text()), indent=1))
        return
    path = cell_path(smoke_k)
    rows = ladder.read_jsonl(path / "retrieval.jsonl")[:5]
    if len(rows) != 5:
        raise RuntimeError(f"{path} does not have five rows for the flex check")
    FLEX_SMOKE.mkdir(parents=True, exist_ok=True)
    (FLEX_SMOKE / "settings.json").write_text((path / "settings.json").read_text())
    with (FLEX_SMOKE / "retrieval.jsonl").open("w") as file:
        for row in rows:
            file.write(row.model_dump_json() + "\n")
    allow_high_reasoning_in_this_process()
    route_env("flex")
    os.environ["RECRAG_ANSWER_WORKERS"] = "3"
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    from benchmark import BaselineResult, answer_saved

    answer_saved(FLEX_SMOKE / "retrieval.jsonl")
    result_lines = [
        line
        for line in (FLEX_SMOKE / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    results = [BaselineResult.model_validate_json(line) for line in result_lines]
    saved = {row.record_id: row for row in rows}
    report_rows = []
    problems = []
    for result in results:
        prefix = len(saved[result.record_id].question_cost.calls)
        response_calls = [
            call
            for call in result.question_cost.calls[prefix:]
            if call.kind == "responses"
        ]
        service_tiers = [call.service_tier for call in response_calls]
        reasoning_tokens = sum(call.reasoning_tokens for call in response_calls)
        report_rows.append(
            {
                "record_id": result.record_id,
                "service_tiers": service_tiers,
                "reasoning_tokens": reasoning_tokens,
                "answer": result.answer,
                "flex_usd": sum(
                    call.estimated_usd or 0
                    for call in response_calls
                    if call.service_tier == "flex"
                ),
            }
        )
        if not result.answer or result.answer.startswith("ERROR"):
            problems.append(f"{result.record_id}: no answer")
        if not response_calls:
            problems.append(f"{result.record_id}: no answer response call")
        elif any(tier != "flex" for tier in service_tiers):
            problems.append(f"{result.record_id}: service tiers {service_tiers}")
    if len(results) != 5:
        problems.append(f"only {len(results)}/5 smoke answers")
    report = {
        "questions": len(results),
        "smoke_k": smoke_k,
        "passed": not problems,
        "problems": problems,
        "median_reasoning_tokens": statistics.median(
            [row["reasoning_tokens"] for row in report_rows]
        )
        if report_rows
        else 0,
        "zero_reasoning": sum(row["reasoning_tokens"] == 0 for row in report_rows),
        "flex_usd": sum(row["flex_usd"] for row in report_rows),
        "rows": report_rows,
    }
    FLEX_CHECK.parent.mkdir(parents=True, exist_ok=True)
    FLEX_CHECK.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if not report["passed"]:
        write_status(
            "failed", "flex service-tier or reasoning check failed", "; ".join(problems)
        )
        raise SystemExit(1)
    target = path / "results.jsonl"
    existing = set()
    if target.exists():
        existing = {
            BaselineResult.model_validate_json(line).record_id
            for line in target.read_text().splitlines()
            if line.strip()
        }
    with target.open("a") as file:
        for line, result in zip(result_lines, results, strict=True):
            if result.record_id not in existing:
                file.write(line + "\n")
    write_status(
        "running",
        f"flex check passed on k{smoke_k}: 5 answers, ${report['flex_usd']:.6f}",
    )


def answer(workers: int, ks: list[int], route: str) -> None:
    if workers > 3:
        raise ValueError("at most 3 answer workers")
    if route == "flex":
        if not FLEX_CHECK.exists() or not json.loads(FLEX_CHECK.read_text()).get(
            "passed"
        ):
            raise RuntimeError("run check-flex first and do not answer until it passes")
    elif not REASONING_CHECK.exists() or not json.loads(
        REASONING_CHECK.read_text()
    ).get("passed"):
        raise RuntimeError(
            "run check-reasoning first and do not answer cells until it passes"
        )
    allow_high_reasoning_in_this_process()
    patch_answer_cooldown()
    route_env(route)
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    plan = [cell_path(k) for k in ks]
    current: list[Path] = []
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(60):
            if current:
                path = current[0]
                progress = (
                    f"answering {path.relative_to(ROOT)}: "
                    f"{count_lines(path / 'results.jsonl')}/{count_lines(path / 'retrieval.jsonl')}"
                )
                if route == "flex":
                    progress += f"; flex spend ${flex_spend():.4f}"
                write_status("running", progress)

    threading.Thread(target=watch, daemon=True).start()
    try:
        for path in plan:
            if not (path / "retrieval.jsonl").exists():
                write_status("failed", f"missing {path.relative_to(ROOT)}")
                raise SystemExit(f"missing {path}")
            cooldowns = 0
            while True:
                progress = light_progress(path)
                if progress.answered == progress.total:
                    break
                current[:] = [path]
                write_status(
                    "running",
                    f"answering {path.relative_to(ROOT)} with {workers} workers: {progress.answered}/{progress.total}",
                )
                answer_cell_in_batches(path, workers, route)
                if route == "flex":
                    sync_flex_ledger()
                progress = light_progress(path)
                if progress.answered == progress.total:
                    break
                if (
                    route == "flex"
                    and flex_unavailable_error(progress.last_error)
                    and cooldowns < 5
                ):
                    cooldowns += 1
                    wait = 60 * cooldowns
                    write_status(
                        "running",
                        f"OpenAI flex capacity wait {wait}s before resuming {path.relative_to(ROOT)}: {progress.answered}/{progress.total}",
                        progress.last_error,
                    )
                    time.sleep(wait)
                    continue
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
        suffix = f"; flex spend ${flex_spend():.4f}" if route == "flex" else ""
        write_status("done", f"HippoRAG cells answered for {ks}{suffix}")
    finally:
        stop.set()


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def retrieval_fingerprint(row: dict) -> str:
    payload = json.dumps(
        [row["retrieval"]["passages"], row["retrieval"]["scores"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def degraded_rerank_data(row: dict) -> bool:
    cost = row.get("question_cost") or {}
    return any(
        call.get("kind") == "responses" for call in cost.get("failed_calls", [])
    ) and not any(call.get("kind") == "responses" for call in cost.get("calls", []))


def validate(ks: list[int]) -> None:
    expected_ids = [record_id(index) for index in QUESTION_IDS]
    expected_set = set(expected_ids)
    problems: list[str] = []
    checks: dict[str, dict] = {}
    rankings: dict[int, dict[str, dict]] = {}
    for k in ks:
        latest = {}
        path = ranking_path(k)
        if path.exists():
            for line in iter_lines(path):
                row = json.loads(line)
                latest[row["record_id"]] = row
        ranking = {}
        for rid, row in latest.items():
            ranking[rid] = {
                "fingerprint": retrieval_fingerprint(row),
                "top_k": (row.get("options") or {}).get("top_k"),
                "passages": len(row["retrieval"]["passages"]),
                "retrieval_error": bool(row.get("retrieval_error")),
                "degraded": degraded_rerank_data(row),
                "started_at": parse_time(row.get("started_at")),
                "cost_calls": len((row.get("question_cost") or {}).get("calls", [])),
                "has_flex_call": any(
                    call.get("kind") == "responses"
                    and call.get("service_tier") == "flex"
                    for call in (row.get("question_cost") or {}).get("calls", [])
                ),
            }
        rankings[k] = ranking
        checks[f"hipporag/top{k}_search"] = {
            "questions": len(ranking),
            "id_order_exact": set(ranking) == expected_set,
            "retrieval_errors": sum(row["retrieval_error"] for row in ranking.values()),
            "degraded_rerank_failures": sum(
                row["degraded"] for row in ranking.values()
            ),
            "fewer_than_k_passages": sum(
                row["passages"] < k for row in ranking.values()
            ),
        }
        if len(ranking) != len(expected_ids) or set(ranking) != expected_set:
            problems.append(f"top{k}: row count or question order differs")
        if checks[f"hipporag/top{k}_search"]["retrieval_errors"]:
            problems.append(f"top{k}: retrieval errors")
        if checks[f"hipporag/top{k}_search"]["degraded_rerank_failures"]:
            problems.append(f"top{k}: degraded rerank rows")
    for k in ks:
        name = f"hipporag/k{k}"
        path = cell_path(k)
        by_id = rankings[k]
        cell_ids = []
        exact_separate = 0
        retrieval_errors = 0
        cost_calls = {}
        upstream_failed = set()
        if (path / "retrieval.jsonl").exists():
            for line in iter_lines(path / "retrieval.jsonl"):
                row = json.loads(line)
                rid = row["record_id"]
                cell_ids.append(rid)
                if row.get("retrieval_error"):
                    retrieval_errors += 1
                    upstream_failed.add(rid)
                cost_calls[rid] = len((row.get("question_cost") or {}).get("calls", []))
                ranking_row = by_id.get(rid)
                if (
                    ranking_row is not None
                    and retrieval_fingerprint(row) == ranking_row["fingerprint"]
                    and (row.get("options") or {}).get("top_k") == k
                    and ranking_row["top_k"] == k
                ):
                    exact_separate += 1
        results_rows = 0
        answered_ids = set()
        failures = 0
        answer_rows_with_flex = 0
        results_path = path / "results.jsonl"
        if results_path.exists():
            for line in iter_lines(results_path):
                row = json.loads(line)
                rid = row["record_id"]
                results_rows += 1
                if row.get("answer") or rid in upstream_failed:
                    answered_ids.add(rid)
                elif rid not in upstream_failed:
                    failures += 1
                prefix = cost_calls.get(rid, 0)
                if any(
                    call.get("kind") == "responses"
                    and call.get("service_tier") == "flex"
                    for call in (row.get("question_cost") or {}).get("calls", [])[
                        prefix:
                    ]
                ):
                    answer_rows_with_flex += 1
        settings_reasoning = None
        settings_top_k = None
        if (path / "settings.json").exists():
            cell_settings = json.loads((path / "settings.json").read_text())
            settings_reasoning = cell_settings["llm"]["reasoning_effort"]
            settings_top_k = cell_settings["retrieval"]["top_k"]
        checks[name] = {
            "questions": len(cell_ids),
            "id_order_exact": cell_ids == expected_ids,
            "retrieval_errors": retrieval_errors,
            "exact_separate_search": exact_separate,
            "settings_reasoning": settings_reasoning,
            "settings_top_k": settings_top_k,
            "results_rows": results_rows,
            "answered": len(answered_ids),
            "answer_failures": failures,
            "answer_rows_high": 0,
            "answer_rows_medium": len(answered_ids),
            "summary_exists": (path / "summary.json").exists(),
        }
        if len(cell_ids) != len(expected_ids) or cell_ids != expected_ids:
            problems.append(f"{name}: row count or question order differs")
        if exact_separate != len(expected_ids):
            problems.append(f"{name}: rows differ from the separate top-{k} search")
        if settings_reasoning != "medium":
            problems.append(
                f"{name}: settings.json requests {settings_reasoning}, not medium"
            )
        if settings_top_k != k:
            problems.append(f"{name}: settings.json retrieval top_k is not {k}")
        if len(answered_ids) != len(expected_ids) or failures:
            problems.append(f"{name}: answers are incomplete")
        if k in FLEX_KS:
            cutoff = flex_started_at() if FLEX_MARKER.exists() else None
            flex_ranking_rows = [
                row
                for row in by_id.values()
                if cutoff is not None
                and row["started_at"] is not None
                and row["started_at"] >= cutoff
            ]
            checks[name].update(
                {
                    "flex_retrieval_rows": len(flex_ranking_rows),
                    "flex_retrieval_rows_with_flex_call": sum(
                        row["has_flex_call"] for row in flex_ranking_rows
                    ),
                    "flex_answer_rows_with_flex_call": answer_rows_with_flex,
                    "flex_spend_usd": flex_spend() if FLEX_LEDGER.exists() else 0.0,
                }
            )
            if answer_rows_with_flex and len(answered_ids) != answer_rows_with_flex:
                problems.append(f"{name}: answered rows without recorded flex calls")
    reasoning_counts = {
        f"k{k}": {
            "high": checks[f"hipporag/k{k}"]["answer_rows_high"],
            "medium": checks[f"hipporag/k{k}"]["answer_rows_medium"],
        }
        for k in ks
    }
    (FRESH / "status/slice2_reasoning_counts.json").write_text(
        json.dumps(reasoning_counts, indent=1) + "\n"
    )
    if VARIATION.exists():
        checks["hipporag/k_variation"] = json.loads(VARIATION.read_text())
    elif set(ks) == set(K_LEVELS):
        problems.append("missing k variation report")
    report = {"checks": checks, "problems": problems}
    VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(1)


def flex_cell_started(k: int) -> bool:
    cutoff = flex_started_at()
    path = ranking_path(k)
    if path.exists():
        for row in ladder.read_jsonl(path):
            if row.started_at is not None and row.started_at >= cutoff:
                return True
    return (cell_path(k) / "retrieval.jsonl").exists() or (
        cell_path(k) / "results.jsonl"
    ).exists()


def child(script: str, *args: str) -> None:
    subprocess.run([sys.executable, script, *args], cwd=ROOT, check=True)


def run_flex(workers: int, ks: list[int], script: str) -> None:
    overflowed: list[int] = []
    completed: list[int] = []
    for k in ks:
        spend = flex_spend()
        estimate = estimate_flex_cell_usd(k)
        started = flex_cell_started(k)
        if not started and spend + estimate > FLEX_CAP_USD:
            record_flex_overflow(k, spend, estimate)
            overflowed.append(k)
            write_status(
                "waiting",
                f"k{k} would exceed the flex cap; it waits for Relay. spend ${spend:.4f}, estimate ${estimate:.4f}",
            )
            continue
        ks_arg = str(k)
        child(script, "retrieve", "--ks", ks_arg, "--route", "flex")
        child(script, "build", "--ks", ks_arg)
        child(script, "check-flex", "--smoke-k", ks_arg)
        child(
            script,
            "answer",
            "--ks",
            ks_arg,
            "--route",
            "flex",
            "--workers",
            str(workers),
        )
        completed.append(k)
    if completed:
        child(script, "validate", "--ks", ",".join(str(k) for k in completed))
    spend = flex_spend()
    write_status(
        "done" if completed and not overflowed else "waiting",
        f"flex cells completed {completed}; overflow to Relay {overflowed}; flex spend ${spend:.4f}/${FLEX_CAP_USD:.2f}",
    )


def run(workers: int, ks: list[int], route: str) -> None:
    try:
        script = str(Path(__file__).resolve())
        if route == "flex":
            run_flex(workers, ks, script)
            return
        if not REASONING_CHECK.exists() or not json.loads(
            REASONING_CHECK.read_text()
        ).get("passed"):
            check_reasoning()
        ks_arg = ",".join(str(k) for k in ks)
        phases = [
            ["retrieve", "--ks", ks_arg, "--route", route],
            ["build", "--ks", ks_arg],
            ["answer", "--workers", str(workers), "--ks", ks_arg, "--route", route],
            ["validate", "--ks", ks_arg],
        ]
        for phase in phases:
            child(script, *phase)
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
        choices=[
            "run",
            "retrieve",
            "retrieve-worker",
            "build",
            "check-reasoning",
            "check-flex",
            "answer",
            "answer-batch",
            "validate",
        ],
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ks")
    parser.add_argument("--route", choices=["relay", "flex"], default="relay")
    parser.add_argument("--smoke-k", type=int, default=50)
    parser.add_argument("--batch-dir", type=Path)
    parser.add_argument("--max-new", type=int)
    args = parser.parse_args()
    ks = parse_ks(args.ks)
    if args.command == "run":
        run(args.workers, ks, args.route)
    elif args.command == "retrieve":
        retrieve(args.limit, ks, args.route, args.max_new)
    elif args.command == "retrieve-worker":
        retrieve_worker(args.limit, ks, args.route, args.max_new)
    elif args.command == "build":
        build(ks)
    elif args.command == "check-reasoning":
        check_reasoning()
    elif args.command == "check-flex":
        check_flex(args.smoke_k)
    elif args.command == "answer":
        answer(args.workers, ks, args.route)
    elif args.command == "answer-batch":
        if args.batch_dir is None:
            raise ValueError("answer-batch needs --batch-dir")
        answer_batch(args.batch_dir, args.route, args.workers)
    else:
        validate(ks)


if __name__ == "__main__":
    main()

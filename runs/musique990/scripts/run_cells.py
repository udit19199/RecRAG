"""Retrieve, answer, validate and summarize the MuSiQue cells.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py retrieve-rag [--workers 3] [--limit N]
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py retrieve-agent live SHARD SHARDS [LIMIT]
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py retrieve-agent nograph SHARD SHARDS [LIMIT]
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py merge-agent live SHARDS
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py smoke METHOD SETUP ROUTE
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py answer-cell METHOD SETUP [--workers 3]
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/run_cells.py validate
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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

import benchmark
from cost import measure, metering_builds, unmetered
from dataset import get_source, load_musique_corpus

MUSIQUE = ROOT / "runs/musique990"
DATASET = "musique"
ROWS_FILE = MUSIQUE / "questions_rows.json"
RELAY_CONFIG = ROOT / "runs/fresh500/config.relay.toml"
RELAY_URL = "http://127.0.0.1:8317/v1"
QUESTION_COUNT = 990
RAG_KS = (100, 50, 20, 10)
AGENT_SHARDS = 3
FLEX_ANSWER_CAP_USD = 2.50
FLEX_RAG_SETUPS = {"k10", "k50", "k100"}
RELAY_NOT_BEFORE = datetime(2026, 12, 2, 12, 45, tzinfo=UTC)
os.environ["RECRAG_MUSIQUE_ROWS"] = str(ROWS_FILE)
os.environ["RECRAG_CONFIG"] = str(RELAY_CONFIG)
os.environ["RECRAG_MEMMAP_RAG"] = "1"


@dataclass(frozen=True, slots=True)
class CellSpec:
    method: str
    setup: str
    top_k: int


CELLS = [
    CellSpec("rag", "k10", 10),
    CellSpec("rag", "k20", 20),
    CellSpec("rag", "k50", 50),
    CellSpec("rag", "k100", 100),
    CellSpec("graphrag", "agent", 10),
    CellSpec("graphrag_nograph", "agent_flex", 10),
    CellSpec("raptor", "k20", 20),
    CellSpec("raptor", "k100", 100),
    CellSpec("hipporag", "k20", 20),
    CellSpec("hipporag", "k100", 100),
    CellSpec("graphrag", "agent_fill100", 100),
]


def write_status(stage: str, progress: str, error: str = "") -> None:
    MUSIQUE.mkdir(parents=True, exist_ok=True)
    (MUSIQUE / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )


def relay_key() -> str:
    import yaml

    config = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())
    return config["access"]["api-keys"][0]


def relay_env() -> None:
    key = relay_key()
    os.environ["RECRAG_LLM_BASE_URL"] = RELAY_URL
    os.environ["RECRAG_LLM_API_KEY"] = key
    os.environ["RECRAG_RESPONSES_BASE_URL"] = RELAY_URL
    os.environ["RECRAG_RESPONSES_API_KEY"] = key
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"


def load_settings() -> benchmark.Settings:
    return benchmark.Settings.model_validate(
        tomllib.loads(RELAY_CONFIG.read_text(encoding="utf-8"))
    )


def cell_path(method: str, setup: str) -> Path:
    return MUSIQUE / "cells" / method / setup


def source_records(limit: int | None = None):
    source = get_source(DATASET)
    indices = list(range(QUESTION_COUNT))[:limit]
    return [source.load_record(index) for index in indices]


def corpus_parts():
    pages = load_musique_corpus()
    documents = benchmark.split_pages(pages)
    key = sha256("\n\n".join(documents).encode()).hexdigest()
    return pages, documents, key


def read_saved(path: Path) -> list[benchmark.SavedRetrieval]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as file:
        return [
            benchmark.SavedRetrieval.model_validate_json(line)
            for line in file
            if line.strip()
        ]


def write_settings(path: Path, top_k: int) -> None:
    settings = load_settings()
    settings.retrieval.top_k = top_k
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text(settings.model_dump_json(indent=2) + "\n")


def expected_ids(limit: int | None = None) -> list[str]:
    return [record.id for record in source_records(limit)]


def validate_rows(
    rows: list[benchmark.SavedRetrieval], method: str, top_k: int, path: Path
) -> None:
    expected = set(expected_ids())
    wanted_method = "graphrag" if method.startswith("graphrag") else method
    for row in rows:
        if row.method != wanted_method:
            raise RuntimeError(f"{path}: row method differs from its cell")
        if row.dataset != DATASET or row.options.top_k != top_k:
            raise RuntimeError(f"{path}: row dataset or top_k differs from its cell")
        if row.record_id not in expected:
            raise RuntimeError(f"{path}: out-of-set question {row.record_id}")


def rewrite_in_question_order(
    path: Path, rows: list[benchmark.SavedRetrieval], limit: int | None
) -> None:
    by_id = {row.record_id: row for row in rows}
    wanted = expected_ids(limit)
    missing = [question_id for question_id in wanted if question_id not in by_id]
    if missing:
        raise RuntimeError(f"{path}: missing {len(missing)} questions")
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        "".join(by_id[question_id].model_dump_json() + "\n" for question_id in wanted)
    )
    temporary.replace(path)


def retrieve_rag(workers: int, limit: int | None) -> None:
    if workers > 3:
        raise ValueError("Normal RAG retrieval uses at most 3 workers on the Mac")
    load_dotenv(ROOT / ".env", override=True)
    settings = load_settings()
    build_record = json.loads((MUSIQUE / "rag/build/build.json").read_text())
    key = build_record["corpus_sha256"]
    index_dir = Path(build_record["index_dir"])
    if not (index_dir / "index_store.json").exists():
        write_status("failed", "checking the Normal RAG index", f"missing {index_dir}")
        raise SystemExit(f"missing Normal RAG index {index_dir}")
    template_storage = benchmark.index_size_mb(index_dir)
    try:
        with (
            metering_builds(settings.pricing),
            benchmark.method_setup("rag")(settings, index_dir, DATASET) as pipeline,
        ):
            for k in RAG_KS:
                path = cell_path("rag", f"k{k}")
                write_settings(path, k)
                retrieval_path = path / "retrieval.jsonl"
                rows = read_saved(retrieval_path)
                validate_rows(rows, "rag", k, retrieval_path)
                done = {row.record_id for row in rows}
                records = [
                    record for record in source_records(limit) if record.id not in done
                ]
                total = len(expected_ids(limit))
                write_status("running", f"rag k{k} retrieval {len(done)}/{total}")

                def one(record, k=k):
                    from rag_retrieval import retrieve as retrieve_dense

                    started_at = datetime.now(UTC)
                    failures: list[benchmark.FailedAttempt] = []
                    context = None
                    with measure(settings.pricing) as cost:
                        for _ in range(benchmark.QUESTION_ATTEMPTS):
                            started = time.perf_counter()
                            try:
                                context = retrieve_dense(
                                    documents=[],
                                    question=record.question,
                                    index_dir=index_dir,
                                    embeddings=pipeline.embeddings,
                                    top_k=k,
                                )
                                break
                            except Exception as exc:  # noqa: BLE001
                                failures.append(
                                    benchmark.FailedAttempt(
                                        error=repr(exc)[:500],
                                        seconds=time.perf_counter() - started,
                                    )
                                )
                    if context is None:
                        raise RuntimeError(
                            f"{record.id} retrieval failed: {failures[-1].error}"
                        )
                    return benchmark.SavedRetrieval(
                        method="rag",
                        dataset=DATASET,
                        record_id=record.id,
                        question_type=record.question_type,
                        question=record.question,
                        canonical_answer=record.answer,
                        expected_answers=list(record.answer_aliases()),
                        supporting_sentences=list(record.supporting_sentences()),
                        retrieval=context,
                        index_dir=index_dir,
                        storage_mb=template_storage,
                        llm_usage=[],
                        question_cost=cost,
                        options=settings.retrieval.model_copy(update={"top_k": k}),
                        corpus_sha256=key,
                        retrieval_error=None,
                        failed_attempts=failures,
                        started_at=started_at,
                        concurrency=workers,
                    )

                if records:
                    first = one(records[0])
                    with retrieval_path.open("a", encoding="utf-8") as file:
                        file.write(first.model_dump_json() + "\n")
                    done.add(first.record_id)
                    print(
                        f"rag k{k} {first.record_id}: {len(first.retrieval.passages)} passages",
                        flush=True,
                    )
                    with ThreadPoolExecutor(workers) as pool:
                        for row in pool.map(one, records[1:]):
                            with retrieval_path.open("a", encoding="utf-8") as file:
                                file.write(row.model_dump_json() + "\n")
                            done.add(row.record_id)
                            if len(done) % 25 == 0 or len(done) == total:
                                write_status(
                                    "running", f"rag k{k} retrieval {len(done)}/{total}"
                                )
                            print(
                                f"rag k{k} {row.record_id}: {len(row.retrieval.passages)} passages",
                                flush=True,
                            )
                rewrite_in_question_order(
                    retrieval_path, read_saved(retrieval_path), limit
                )
                write_status(
                    "running", f"rag k{k} retrieval complete ({total} questions)"
                )
                print(f"COMPLETE rag k{k}: {total} questions", flush=True)
    except Exception as exc:
        write_status("failed", "Normal RAG retrieval stopped", repr(exc)[:500])
        raise


def retrieve_raptor(k: int, workers: int) -> None:
    load_dotenv(ROOT / ".env", override=True)
    for key in (
        "RECRAG_LLM_BASE_URL",
        "RECRAG_LLM_API_KEY",
        "RECRAG_RESPONSES_BASE_URL",
        "RECRAG_RESPONSES_API_KEY",
        "RECRAG_CHAT_BASE_URL",
    ):
        os.environ.pop(key, None)
    settings = load_settings()
    if k == 100:
        os.environ["RECRAG_RAPTOR_TOKEN_CAP"] = "0"
        settings.retrieval.top_k = k
    build_record = json.loads((MUSIQUE / "raptor/build/build.json").read_text())
    index_dir = Path(build_record["index_dir"])
    corpus_key = build_record["corpus_sha256"]
    if not (index_dir / "raptor_tree.json").exists():
        raise SystemExit(f"missing RAPTOR tree in {index_dir}")
    path = cell_path("raptor", f"k{k}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text(settings.model_dump_json(indent=1))
    retrieval_path = path / "retrieval.jsonl"
    rows = read_saved(retrieval_path)
    done = {row.record_id for row in rows}
    records = [record for record in source_records() if record.id not in done]
    total = len(expected_ids(None))
    storage = benchmark.index_size_mb(index_dir)
    write_status("running", f"raptor k{k} retrieval {len(done)}/{total}")

    from raptor_retrieval import retrieve as retrieve_tree

    with (
        metering_builds(settings.pricing),
        benchmark.method_setup("rag")(settings, index_dir, DATASET) as pipeline,
    ):

        def one(record):
            started_at = datetime.now(UTC)
            failures: list[benchmark.FailedAttempt] = []
            context = None
            with measure(settings.pricing) as cost:
                for _ in range(benchmark.QUESTION_ATTEMPTS):
                    started = time.perf_counter()
                    try:
                        context = retrieve_tree(
                            documents=[],
                            question=record.question,
                            index_dir=index_dir,
                            embeddings=pipeline.embeddings,
                            llm=pipeline.llm,
                            top_k=k,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        failures.append(
                            benchmark.FailedAttempt(
                                error=repr(exc)[:500],
                                seconds=time.perf_counter() - started,
                            )
                        )
            if context is None:
                raise RuntimeError(f"{record.id} retrieval failed: {failures[-1].error}")
            return benchmark.SavedRetrieval(
                method="raptor",
                dataset=DATASET,
                record_id=record.id,
                question_type=record.question_type,
                question=record.question,
                canonical_answer=record.answer,
                expected_answers=list(record.answer_aliases()),
                supporting_sentences=list(record.supporting_sentences()),
                retrieval=context,
                index_dir=index_dir,
                storage_mb=storage,
                llm_usage=[],
                question_cost=cost,
                options=settings.retrieval.model_copy(update={"top_k": k}),
                corpus_sha256=corpus_key,
                retrieval_error=None,
                failed_attempts=failures,
                started_at=started_at,
                concurrency=workers,
            )

        if records:
            first = one(records[0])
            with retrieval_path.open("a", encoding="utf-8") as file:
                file.write(first.model_dump_json() + "\n")
            done.add(first.record_id)
            print(f"raptor k{k} {first.record_id}: {len(first.retrieval.passages)} passages", flush=True)
            with ThreadPoolExecutor(workers) as pool:
                for row in pool.map(one, records[1:]):
                    with retrieval_path.open("a", encoding="utf-8") as file:
                        file.write(row.model_dump_json() + "\n")
                    done.add(row.record_id)
                    if len(done) % 25 == 0 or len(done) == total:
                        write_status("running", f"raptor k{k} retrieval {len(done)}/{total}")
        rewrite_in_question_order(retrieval_path, read_saved(retrieval_path), None)
    write_status("running", f"raptor k{k} retrieval complete ({total} questions)")
    print(f"COMPLETE raptor k{k}: {total} questions", flush=True)


def retrieve_hipporag(k: int, workers: int) -> None:
    load_dotenv(ROOT / ".env", override=True)
    for key in (
        "RECRAG_LLM_BASE_URL",
        "RECRAG_LLM_API_KEY",
        "RECRAG_RESPONSES_BASE_URL",
        "RECRAG_RESPONSES_API_KEY",
        "RECRAG_CHAT_BASE_URL",
    ):
        os.environ.pop(key, None)
    os.environ["RECRAG_QUESTION_SERVICE_TIER"] = "flex"
    settings = load_settings()
    build_record = json.loads((MUSIQUE / "hipporag/build/build.json").read_text())
    index_dir = Path(build_record["index_dir"])
    corpus_key = build_record["corpus_sha256"]
    if not (index_dir / "index.complete").exists():
        raise SystemExit(f"missing complete HippoRAG index in {index_dir}")
    path = cell_path("hipporag", f"k{k}")
    write_settings(path, k)
    retrieval_path = path / "retrieval.jsonl"
    rows = read_saved(retrieval_path)
    validate_rows(rows, "hipporag", k, retrieval_path)
    done = {row.record_id for row in rows}
    records = [record for record in source_records() if record.id not in done]
    total = len(expected_ids(None))
    storage = benchmark.index_size_mb(index_dir)
    write_status("running", f"hipporag k{k} retrieval {len(done)}/{total}")

    from hipporag_retrieval import retrieve as retrieve_graph

    with (
        metering_builds(settings.pricing),
        benchmark.method_setup("hipporag")(settings, index_dir, DATASET) as pipeline,
    ):
        indexed_corpora: set[str] = set()

        def one(record):
            started_at = datetime.now(UTC)
            failures: list[benchmark.FailedAttempt] = []
            context = None
            with measure(settings.pricing) as cost:
                for _ in range(benchmark.QUESTION_ATTEMPTS):
                    started = time.perf_counter()
                    try:
                        context = retrieve_graph(
                            pipeline=pipeline,
                            documents=[],
                            corpus_key=corpus_key,
                            indexed_corpora=indexed_corpora,
                            question=record.question,
                            top_k=k,
                        )
                        break
                    except Exception as exc:  # noqa: BLE001
                        failures.append(
                            benchmark.FailedAttempt(
                                error=repr(exc)[:500],
                                seconds=time.perf_counter() - started,
                            )
                        )
            if context is None:
                raise RuntimeError(f"{record.id} retrieval failed: {failures[-1].error}")
            return benchmark.SavedRetrieval(
                method="hipporag",
                dataset=DATASET,
                record_id=record.id,
                question_type=record.question_type,
                question=record.question,
                canonical_answer=record.answer,
                expected_answers=list(record.answer_aliases()),
                supporting_sentences=list(record.supporting_sentences()),
                retrieval=context,
                index_dir=index_dir,
                storage_mb=storage,
                llm_usage=[],
                question_cost=cost,
                options=settings.retrieval.model_copy(update={"top_k": k}),
                corpus_sha256=corpus_key,
                retrieval_error=None,
                failed_attempts=failures,
                started_at=started_at,
                concurrency=workers,
            )

        if records:
            first = one(records[0])
            with retrieval_path.open("a", encoding="utf-8") as file:
                file.write(first.model_dump_json() + "\n")
            done.add(first.record_id)
            print(f"hipporag k{k} {first.record_id}: {len(first.retrieval.passages)} passages", flush=True)
            with ThreadPoolExecutor(workers) as pool:
                for row in pool.map(one, records[1:]):
                    with retrieval_path.open("a", encoding="utf-8") as file:
                        file.write(row.model_dump_json() + "\n")
                    done.add(row.record_id)
                    if len(done) % 25 == 0 or len(done) == total:
                        write_status("running", f"hipporag k{k} retrieval {len(done)}/{total}")
        rewrite_in_question_order(retrieval_path, read_saved(retrieval_path), None)
    write_status("running", f"hipporag k{k} retrieval complete ({total} questions)")
    print(f"COMPLETE hipporag k{k}: {total} questions", flush=True)


def relay_reset_seconds(exc: BaseException) -> int | None:
    text = str(exc)
    if "429" not in text and "cooldown" not in text and "rate_limit" not in text:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    if not match:
        return 30
    return max(5, int(match.group(1)) + 5)


def wait_for_relay_window() -> None:
    seconds = (RELAY_NOT_BEFORE - datetime.now(UTC)).total_seconds()
    if seconds > 0:
        print(
            f"Relay cells wait for the cooldown window: sleeping {round(seconds)}s",
            flush=True,
        )
        time.sleep(seconds)


def prepare_agent(variant: str) -> None:
    if variant not in {"live", "nograph"}:
        raise ValueError("variant must be live or nograph")
    if os.environ.get("RECRAG_ROUTE") == "flex":
        flex_env()
    else:
        relay_env()
    if variant == "nograph":
        os.environ["RECRAG_AGENT_NO_GRAPH"] = "1"
    else:
        os.environ.pop("RECRAG_AGENT_NO_GRAPH", None)
    import graphrag_retrieval

    if graphrag_retrieval.no_graph_agent() != (variant == "nograph"):
        raise RuntimeError(f"graph switch does not match {variant}")

    def refuse_build(*args, **kwargs):
        raise RuntimeError("Graph not found: refusing to build a new one.")

    graphrag_retrieval.GraphRAG.construct = refuse_build


def agent_index(settings: benchmark.Settings, corpus_key: str) -> Path:
    return (
        MUSIQUE
        / "graphrag"
        / "indexes"
        / benchmark.index_key("graphrag", DATASET, corpus_key, settings)
    )


def agent_cell_method(variant: str) -> str:
    return "graphrag_nograph" if variant == "nograph" else "graphrag"


def agent_work_dir(
    variant: str, shard: int, shards: int, limit: int | None = None
) -> Path:
    suffix = f"-limit{limit}" if limit else ""
    return MUSIQUE / "work" / f"{variant}-s{shard}-of-{shards}{suffix}"


def shard_status(path: Path, stage: str, progress: str, error: str = "none") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "stage": stage,
                "progress": progress,
                "last_error": error,
                "updated": datetime.now(UTC).isoformat(),
            },
            indent=1,
        )
        + "\n"
    )


def retrieve_agent(variant: str, shard: int, shards: int, limit: int | None) -> None:
    load_dotenv(ROOT / ".env", override=True)
    wait_for_relay_window()
    prepare_agent(variant)
    os.environ["RECRAG_CONCURRENCY"] = str(shards)
    settings = load_settings()
    all_records = source_records()
    selected = all_records[shard::shards]
    if limit:
        selected = selected[:limit]
    if not selected:
        raise SystemExit("empty shard")
    out = agent_work_dir(variant, shard, shards, limit)
    out.mkdir(parents=True, exist_ok=True)
    retrieval_path = out / "retrieval.jsonl"
    status_path = out / "status.json"
    rows = read_saved(retrieval_path)
    kept_rows = [row for row in rows if row.retrieval_error is None]
    if len(kept_rows) != len(rows):
        retrieval_path.write_text(
            "".join(row.model_dump_json() + "\n" for row in kept_rows)
        )
    rows = kept_rows
    done = {row.record_id for row in rows}
    shard_status(status_path, "running", f"{len(done)}/{len(selected)} resumed")
    build_record = json.loads((MUSIQUE / "graphrag/build/build.json").read_text())
    key = build_record["corpus_sha256"]
    index_dir = Path(build_record["index_dir"])
    pages = []
    documents = []
    if not (index_dir / "graph.complete").exists():
        shard_status(
            status_path, "failed", "checking graph", "graph.complete is missing"
        )
        raise SystemExit(f"No complete graph at {index_dir}; refusing to build")
    (out / "settings.json").write_text(settings.model_dump_json(indent=2) + "\n")
    attempts = int(
        os.environ.get("RECRAG_QUESTION_ATTEMPTS", benchmark.QUESTION_ATTEMPTS)
    )
    consecutive_failures = 0
    try:
        with (
            metering_builds(settings.pricing) as build_cost,
            benchmark.method_setup("graphrag")(
                settings, index_dir, DATASET
            ) as pipeline,
        ):
            search = partial(
                benchmark.search_method,
                method="graphrag",
                pipeline=pipeline,
                documents=documents,
                pages=pages,
                corpus_key=key,
                indexed_corpora=set(),
                index_dir=index_dir,
                top_k=settings.retrieval.top_k,
            )
            if os.environ.get("RECRAG_WARMUP", "1") != "0":
                with unmetered():
                    search(benchmark.WARMUP_QUESTION)
            for position, record in enumerate(selected, start=1):
                if record.id in done:
                    continue
                started_at = datetime.now(UTC)
                failures: list[benchmark.FailedAttempt] = []
                retrieval = None
                steps = []
                cooldowns = 0
                with measure(settings.pricing) as question_cost:
                    attempt = 0
                    while attempt < attempts:
                        started = time.perf_counter()
                        try:
                            retrieval = search(record.question)
                            steps = benchmark.refine_retrieval(
                                record.question,
                                retrieval,
                                search,
                                pipeline.llm,
                                settings.retrieval,
                                None,
                            )
                        except Exception as exc:  # noqa: BLE001
                            cooldown = relay_reset_seconds(exc)
                            if cooldown is not None and cooldowns < 20:
                                cooldowns += 1
                                shard_status(
                                    status_path,
                                    "running",
                                    f"{len(done)}/{len(selected)}; Relay cooldown {cooldown}s",
                                )
                                print(
                                    f"Relay cooldown: sleeping {cooldown}s before retrying {record.id}",
                                    flush=True,
                                )
                                time.sleep(cooldown)
                                continue
                            failures.append(
                                benchmark.FailedAttempt(
                                    error=repr(exc)[:500],
                                    seconds=time.perf_counter() - started,
                                )
                            )
                            retrieval = None
                            attempt += 1
                            continue
                        retrieval.retrieval_seconds = (
                            time.perf_counter()
                            - started
                            - retrieval.construction_seconds
                        )
                        break
                failed = retrieval is None
                consecutive_failures = consecutive_failures + 1 if failed else 0
                saved = benchmark.SavedRetrieval(
                    method="graphrag",
                    dataset=DATASET,
                    record_id=record.id,
                    question_type=record.question_type,
                    question=record.question,
                    canonical_answer=record.answer,
                    expected_answers=list(record.answer_aliases()),
                    supporting_sentences=list(record.supporting_sentences()),
                    retrieval=retrieval
                    or benchmark.RetrievedContext(
                        passages=[],
                        scores=[],
                        construction_seconds=0,
                        retrieval_seconds=0,
                    ),
                    index_dir=index_dir,
                    storage_mb=benchmark.index_size_mb(index_dir),
                    llm_usage=[
                        benchmark.Usage(
                            prompt_tokens=call.input_tokens,
                            completion_tokens=call.output_tokens,
                            total_tokens=call.input_tokens + call.output_tokens,
                        )
                        for call in question_cost.calls
                        if call.kind == "responses"
                    ],
                    question_cost=question_cost,
                    reasoning_steps=steps,
                    options=settings.retrieval,
                    corpus_sha256=key,
                    retrieval_error=failures[-1].error if failed else None,
                    failed_attempts=failures,
                    started_at=started_at,
                    concurrency=shards,
                )
                with retrieval_path.open("a", encoding="utf-8") as file:
                    file.write(saved.model_dump_json() + "\n")
                done.add(record.id)
                shard_status(status_path, "running", f"{len(done)}/{len(selected)}")
                print(
                    f"{variant} shard {shard}: saved retrieval for {record.id}",
                    flush=True,
                )
                if consecutive_failures >= benchmark.MAX_CONSECUTIVE_FAILURES:
                    shard_status(
                        status_path,
                        "failed",
                        f"{len(done)}/{len(selected)}",
                        saved.retrieval_error or "repeated failures",
                    )
                    raise RuntimeError(
                        f"{consecutive_failures} questions failed in a row; last error: {saved.retrieval_error}"
                    )
        (out / "build_cost.json").write_text(
            benchmark.BuildCostReport(
                cost=build_cost,
                list_usd=build_cost.list_usd(settings.pricing),
                billed_usd=build_cost.estimated_usd,
            ).model_dump_json(indent=2)
        )
    except Exception as exc:
        shard_status(
            status_path, "failed", f"{len(done)}/{len(selected)}", repr(exc)[:500]
        )
        raise
    final_rows = read_saved(retrieval_path)
    failed_rows = sum(row.retrieval_error is not None for row in final_rows)
    if len(done) != len(selected) or failed_rows:
        shard_status(
            status_path,
            "failed",
            f"{len(done)}/{len(selected)}",
            f"incomplete shard or {failed_rows} failed retrieval rows",
        )
        raise SystemExit(1)
    shard_status(status_path, "done", f"{len(done)}/{len(selected)}")
    print("RETRIEVAL", retrieval_path, flush=True)


def merge_agent(variant: str, shards: int) -> None:
    prepare_agent(variant)
    rows = []
    shard_paths = []
    for shard in range(shards):
        path = agent_work_dir(variant, shard, shards) / "retrieval.jsonl"
        shard_paths.append(str(path.relative_to(ROOT)))
        rows.extend(read_saved(path))
    by_id = {}
    for row in rows:
        if row.record_id in by_id:
            raise SystemExit(f"duplicate row for {row.record_id}")
        by_id[row.record_id] = row
    wanted = expected_ids()
    if set(by_id) != set(wanted):
        missing = sorted(set(wanted) - set(by_id))
        extra = sorted(set(by_id) - set(wanted))
        raise SystemExit(
            f"merged rows differ: missing {missing[:5]} ({len(missing)}), extra {extra[:5]} ({len(extra)})"
        )
    method = agent_cell_method(variant)
    out = cell_path(method, "agent")
    write_settings(out, 10)
    ordered = [by_id[question_id] for question_id in wanted]
    retrieval_text = "".join(row.model_dump_json() + "\n" for row in ordered)
    retrieval_path = out / "retrieval.jsonl"
    if retrieval_path.exists() and retrieval_path.read_text() != retrieval_text:
        raise SystemExit(
            f"{retrieval_path} exists with different content; refusing to overwrite"
        )
    retrieval_path.write_text(retrieval_text)
    (out / "cell.json").write_text(
        json.dumps(
            {
                "method": "graphrag",
                "variant": "RECRAG_AGENT_NO_GRAPH=1"
                if variant == "nograph"
                else "graph on, agentic retrieval",
                "questions": len(ordered),
                "shards": shard_paths,
                "reasoning_effort": "medium",
                "relay": True,
            },
            indent=1,
        )
        + "\n"
    )
    print("MERGED", retrieval_path, len(ordered), flush=True)


def patch_answer_cooldown() -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_musique_cooldown", False):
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

    infer._musique_cooldown = True
    ResponsesLLM.infer = infer


def flex_env() -> None:
    for key in (
        "RECRAG_LLM_BASE_URL",
        "RECRAG_LLM_API_KEY",
        "RECRAG_RESPONSES_BASE_URL",
        "RECRAG_RESPONSES_API_KEY",
        "RECRAG_CHAT_BASE_URL",
    ):
        os.environ.pop(key, None)
    load_dotenv(ROOT / ".env", override=True)
    os.environ["RECRAG_QUESTION_SERVICE_TIER"] = "flex"
    os.environ.pop("RECRAG_FORCED_ANSWER", None)


def prepare_answers(workers: int, route: str) -> None:
    if route == "relay":
        wait_for_relay_window()
        patch_answer_cooldown()
        relay_env()
        os.environ.pop("RECRAG_QUESTION_SERVICE_TIER", None)
    elif route == "flex":
        flex_env()
    else:
        raise ValueError("answer route must be flex or relay")
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"


def rows_json(path: Path) -> list[dict]:
    return list(iter_rows_json(path))


def iter_rows_json(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def response_calls(row: dict) -> list[dict]:
    return [
        call
        for call in (row.get("question_cost") or {}).get("calls", [])
        if call.get("kind") == "responses"
    ]


def final_response_call(row: dict) -> dict:
    responses = response_calls(row)
    return responses[-1] if responses else {}


def answer_reasoning(row: dict) -> int:
    return int(final_response_call(row).get("reasoning_tokens", 0))


def final_flex_cost(row: dict) -> float:
    call = final_response_call(row)
    if call.get("service_tier") != "flex":
        return 0.0
    return float(call.get("estimated_usd") or 0)


def flex_cost(row: dict) -> float:
    return sum(
        float(call.get("estimated_usd") or 0)
        for call in response_calls(row)
        if call.get("service_tier") == "flex"
    )


def smoke_dir_for(route: str, method: str, setup: str) -> Path:
    return MUSIQUE / "work" / "smoke" / route / method / setup


def smoke(method: str, setup: str, route: str) -> dict:
    path = cell_path(method, setup)
    retrieval = read_saved(path / "retrieval.jsonl")
    if len(retrieval) != QUESTION_COUNT:
        raise RuntimeError(
            f"{path}: smoke needs a full {QUESTION_COUNT}-question retrieval cell first"
        )
    smoke_dir = smoke_dir_for(route, method, setup)
    smoke_dir.mkdir(parents=True, exist_ok=True)
    (smoke_dir / "settings.json").write_text((path / "settings.json").read_text())
    (smoke_dir / "retrieval.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in retrieval[:5])
    )
    prepare_answers(1, route)
    benchmark.answer_saved(smoke_dir / "retrieval.jsonl")
    results = rows_json(smoke_dir / "results.jsonl")
    reasoning = [answer_reasoning(row) for row in results if row.get("answer")]
    zero = sum(value == 0 for value in reasoning)
    tiers = sorted(
        {str(final_response_call(row).get("service_tier")) for row in results}
    )
    cost = sum(final_flex_cost(row) for row in results)
    report = {
        "cell": f"{method}/{setup}",
        "route": route,
        "answers": len(results),
        "reasoning_tokens": reasoning,
        "median": statistics.median(reasoning) if reasoning else 0,
        "zero": zero,
        "service_tiers": tiers,
        "flex_cost_usd": cost,
    }
    report["reasoning_rule"] = (
        "relay: medium emits no reasoning tokens, so five answers is the gate"
        if route == "relay"
        else "median above zero and no zero-reasoning answers"
    )
    report["passed"] = (
        len(results) == 5
        and len(reasoning) == 5
        and (route == "relay" or (report["median"] > 0 and zero == 0))
        and (route != "flex" or (tiers == ["flex"] and cost > 0))
    )
    report_path = smoke_dir / "smoke_reasoning.json"
    report_path.write_text(json.dumps(report, indent=1) + "\n")
    (path / "smoke_reasoning.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    if not report["passed"]:
        raise SystemExit(1)
    return report


def flex_spent() -> float:
    total = 0.0
    paths = []
    for setup in sorted(FLEX_RAG_SETUPS):
        paths.append(cell_path("rag", setup) / "results.jsonl")
        paths.append(smoke_dir_for("flex", "rag", setup) / "results.jsonl")
    paths.append(cell_path("graphrag", "agent") / "results.jsonl")
    paths.append(smoke_dir_for("flex", "graphrag", "agent") / "results.jsonl")
    for path in paths:
        total += sum(flex_cost(row) for row in rows_json(path))
    return total


def existing_route(path: Path) -> str | None:
    tiers = {
        final_response_call(row).get("service_tier")
        for row in rows_json(path / "results.jsonl")
    }
    tiers.discard(None)
    if "flex" in tiers:
        return "flex"
    if tiers:
        return "relay"
    return None


def choose_answer_route(method: str, setup: str) -> str:
    if os.environ.get("RECRAG_ROUTE") == "flex":
        return "flex"
    path = cell_path(method, setup)
    started = existing_route(path)
    if started:
        return started
    if method != "rag" or setup not in FLEX_RAG_SETUPS:
        return "relay"
    probe = smoke_dir_for("flex", method, setup) / "smoke_reasoning.json"
    if not probe.exists() or not json.loads(probe.read_text()).get("passed"):
        smoke(method, setup, "flex")
    report = json.loads(probe.read_text())
    smoke_cost = float(report.get("flex_cost_usd") or 0)
    if smoke_cost <= 0:
        return "relay"
    estimated = smoke_cost / 5 * QUESTION_COUNT * 1.15
    remaining = FLEX_ANSWER_CAP_USD - flex_spent()
    decision = {
        "cell": f"{method}/{setup}",
        "smoke_flex_cost_usd": smoke_cost,
        "estimated_cell_cost_usd": estimated,
        "flex_spent_usd": flex_spent(),
        "remaining_cap_usd": remaining,
        "route": "flex" if estimated <= remaining else "relay",
    }
    (path / "answer_route.json").write_text(json.dumps(decision, indent=1) + "\n")
    return decision["route"]


def smoke_passed(method: str, setup: str, route: str) -> bool:
    path = smoke_dir_for(route, method, setup) / "smoke_reasoning.json"
    return path.exists() and bool(json.loads(path.read_text()).get("passed"))


def answer_cell(method: str, setup: str, workers: int) -> None:
    if workers != 3:
        raise ValueError("answer workers must be 3")
    path = cell_path(method, setup)
    route = choose_answer_route(method, setup)
    if not smoke_passed(method, setup, route):
        smoke(method, setup, route)
    prepare_answers(workers, route)
    write_status("running", f"answering {method}/{setup} on {route}")
    benchmark.answer_saved(path / "retrieval.jsonl")
    progress = progress_of(path)
    if progress[0] != progress[1]:
        write_status("failed", f"{method}/{setup} answered {progress[0]}/{progress[1]}")
        raise SystemExit(1)
    write_status(
        "running", f"answered {method}/{setup} on {route}: {progress[0]}/{progress[1]}"
    )


def progress_of(path: Path):
    retrieval = rows_json(path / "retrieval.jsonl")
    upstream_failed = {
        row["record_id"] for row in retrieval if row.get("retrieval_error")
    }
    results = rows_json(path / "results.jsonl")
    expected = {row["record_id"] for row in retrieval}
    results = [row for row in results if row["record_id"] in expected]
    processed = {
        row["record_id"]
        for row in results
        if row.get("answer") or row["record_id"] in upstream_failed
    }
    failures = [
        row
        for row in results
        if not row.get("answer") and row["record_id"] not in upstream_failed
    ]
    return len(processed), len(retrieval), len(failures)


TRACE_EVIDENCE = re.compile(r"^\[E[0-9a-f]{6}\] (\{.*\})\s*$")


def trace_evidence_capacity(row: dict) -> int:
    keys = set()
    for step in row.get("retrieval", {}).get("trace", []):
        if step.get("tool") not in {"vector_search", "cypher_search"}:
            continue
        for line in str(step.get("output") or "").splitlines():
            match = TRACE_EVIDENCE.match(line)
            if not match:
                continue
            content = match.group(1)
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                continue
            text = payload.get("text") if step.get("tool") == "vector_search" else content
            keys.add(" ".join(str(text).lower().split()))
    return len(keys)


def wrong_passages(row: dict, top_k: int, method: str) -> bool:
    actual = len(row.get("retrieval", {}).get("passages", []))
    if actual < 1 or actual > top_k:
        return True
    if actual == top_k:
        return False
    if method == "raptor":
        return top_k == 100
    if any(step.get("tool") == "agent_then_rag_k100_fill" for step in row.get("retrieval", {}).get("trace", [])):
        return actual not in {98, 99, 100}
    capacity = trace_evidence_capacity(row)
    return not capacity or actual != min(top_k, capacity)


def validate() -> dict:
    expected = expected_ids()
    problems = []
    report = {"cells": {}, "problems": problems}
    for spec in CELLS:
        path = cell_path(spec.method, spec.setup)
        name = f"{spec.method}/{spec.setup}"
        retrieval_rows = 0
        retrieval_ids = []
        retrieval_errors = 0
        wrong_passage_count = 0
        cypher = 0
        wrong_retrieval_shape = 0
        expected_method = "graphrag" if spec.method == "graphrag_nograph" else spec.method
        for row in iter_rows_json(path / "retrieval.jsonl"):
            retrieval_rows += 1
            retrieval_ids.append(row["record_id"])
            retrieval_errors += bool(row.get("retrieval_error"))
            wrong_passage_count += wrong_passages(row, spec.top_k, spec.method)
            wrong_retrieval_shape += not (
                row.get("dataset") == "musique"
                and row.get("method") == expected_method
                and row.get("options", {}).get("top_k") == spec.top_k
            )
            cypher += sum(
                1
                for step in row.get("retrieval", {}).get("trace", [])
                if step.get("tool") == "cypher_search"
            )
        result_rows = 0
        answered_nonempty = 0
        answer_failures = 0
        reasoning = []
        response_tiers = set()
        final_response_tiers = set()
        cell_flex_cost = 0.0
        result_ids = []
        wrong_result_shape = 0
        for row in iter_rows_json(path / "results.jsonl"):
            result_rows += 1
            result_ids.append(row["record_id"])
            answered_nonempty += bool(row.get("answer"))
            wrong_result_shape += not (
                row.get("dataset") == "musique"
                and row.get("method") == expected_method
                and row.get("options", {}).get("top_k") == spec.top_k
            )
            answer_failures += not row.get("answer") and not row.get("retrieval_error")
            if row.get("answer"):
                reasoning.append(answer_reasoning(row))
            response_tiers.update(
                str(call.get("service_tier")) for call in response_calls(row)
            )
            final_response_tiers.add(str(final_response_call(row).get("service_tier")))
            cell_flex_cost += flex_cost(row)
        settings_reasoning = None
        if (path / "settings.json").exists():
            settings_reasoning = json.loads((path / "settings.json").read_text())[
                "llm"
            ]["reasoning_effort"]
        response_tiers = sorted(response_tiers)
        final_response_tiers = sorted(final_response_tiers)
        route_path = path / "answer_route.json"
        answer_route = (
            json.loads(route_path.read_text()).get("route")
            if route_path.exists()
            else "flex"
            if final_response_tiers == ["flex"]
            else "relay"
        )
        item = {
            "retrieval_rows": retrieval_rows,
            "unique_retrieval_ids": len(set(retrieval_ids)),
            "id_order_exact": retrieval_ids == expected,
            "retrieval_errors": retrieval_errors,
            "wrong_passage_count": wrong_passage_count,
            "wrong_retrieval_shape": wrong_retrieval_shape,
            "result_rows": result_rows,
            "unique_result_ids": len(set(result_ids)),
            "result_ids_exact": sorted(result_ids) == sorted(expected),
            "wrong_result_shape": wrong_result_shape,
            "answered_nonempty": answered_nonempty,
            "answer_failures": answer_failures,
            "settings_reasoning": settings_reasoning,
            "answer_route": answer_route,
            "response_service_tiers": response_tiers,
            "final_response_service_tiers": final_response_tiers,
            "flex_cost_usd": cell_flex_cost,
            "answer_reasoning_median": statistics.median(reasoning)
            if reasoning
            else None,
            "answer_reasoning_zero": sum(value == 0 for value in reasoning),
            "cypher_calls": cypher,
        }
        item["complete"] = (
            item["retrieval_rows"] == QUESTION_COUNT
            and item["unique_retrieval_ids"] == QUESTION_COUNT
            and item["id_order_exact"]
            and not item["retrieval_errors"]
            and not item["wrong_passage_count"]
            and not item["wrong_retrieval_shape"]
            and item["result_rows"] == QUESTION_COUNT
            and item["unique_result_ids"] == QUESTION_COUNT
            and item["result_ids_exact"]
            and not item["wrong_result_shape"]
            and item["answered_nonempty"] == QUESTION_COUNT
            and item["settings_reasoning"] == "medium"
            and len(final_response_tiers) == 1
            and (spec.method != "graphrag_nograph" or cypher == 0)
        )
        if not item["complete"]:
            problems.append(name)
        report["cells"][name] = item
    report["shared_flex_cost_usd"] = flex_spent()
    report["flex_cap_usd"] = FLEX_ANSWER_CAP_USD
    report["within_flex_cap"] = report["shared_flex_cost_usd"] <= FLEX_ANSWER_CAP_USD
    report["complete"] = not problems and report["within_flex_cap"]
    if not report["within_flex_cap"] and "flex answer cap" not in problems:
        problems.append("flex answer cap")
    (MUSIQUE / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)
    return report


def summarize() -> dict:
    summary = {"cells": {}}
    for spec in CELLS:
        path = cell_path(spec.method, spec.setup)
        name = f"{spec.method}/{spec.setup}"
        hops = {}
        questions = 0
        answered = 0
        answer_failures = 0
        exact_total = 0.0
        for row in iter_rows_json(path / "results.jsonl"):
            questions += 1
            answered += bool(row.get("answer"))
            answer_failures += not row.get("answer") and not row.get("retrieval_error")
            exact = row.get("exact_match") or 0
            exact_total += exact
            hop = row.get("question_type") or "unknown"
            bucket = hops.setdefault(
                hop, {"questions": 0, "answered": 0, "exact_match": 0.0, "scored": 0}
            )
            bucket["questions"] += 1
            bucket["answered"] += bool(row.get("answer"))
            bucket["exact_match"] += exact
            bucket["scored"] += row.get("exact_match") is not None
        for bucket in hops.values():
            scored = bucket.pop("scored")
            bucket["exact_match_percent"] = (
                round(100 * bucket["exact_match"] / scored, 1) if scored else None
            )
        summary["cells"][name] = {
            "questions": questions,
            "answered": answered,
            "answer_failures": answer_failures,
            "exact_match": exact_total,
            "by_hop": dict(sorted(hops.items())),
        }
    (MUSIQUE / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=[
            "retrieve-rag",
            "retrieve-raptor",
            "retrieve-hipporag",
            "retrieve-agent",
            "merge-agent",
            "smoke",
            "answer-cell",
            "validate",
            "summarize",
        ],
    )
    parser.add_argument("args", nargs="*")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.command == "retrieve-rag":
        retrieve_rag(args.workers or 3, args.limit)
    elif args.command == "retrieve-raptor":
        retrieve_raptor(int(args.args[0]) if args.args else 20, args.workers or 2)
    elif args.command == "retrieve-hipporag":
        retrieve_hipporag(int(args.args[0]) if args.args else 20, args.workers or 2)
    elif args.command == "retrieve-agent":
        retrieve_agent(
            args.args[0],
            int(args.args[1]),
            int(args.args[2]),
            int(args.args[3]) if len(args.args) > 3 else None,
        )
    elif args.command == "merge-agent":
        merge_agent(args.args[0], int(args.args[1]))
    elif args.command == "smoke":
        smoke(args.args[0], args.args[1], args.args[2])
    elif args.command == "answer-cell":
        answer_cell(args.args[0], args.args[1], args.workers or 3)
    elif args.command == "validate":
        report = validate()
        if not report["complete"]:
            raise SystemExit(1)
    else:
        summarize()


if __name__ == "__main__":
    main()

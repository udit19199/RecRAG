"""Slice 4 graph-off agent cells.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_graphoff.py retrieve CELL SHARD SHARDS [LIMIT]
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_graphoff.py merge CELL SHARDS
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_graphoff.py answer CELL
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_graphoff.py verify CELL

CELL is new500 or earlier250. Retrieval shards are intermediate and resumable;
merge writes the required cell under runs/fresh500/cells, and answer uses
benchmark.answer_saved unchanged apart from Relay cooldown retries.
"""

from __future__ import annotations

import json
import os
import sys
import time
import tomllib
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from slice4_common import (  # noqa: E402
    FRESH,
    ROOT as COMMON_ROOT,
    embedding_credits_exhausted,
    patch_graph_index_for_existing_medium_index,
    prepare_relay_high,
    relay_reset_seconds,
    write_slice_status,
)

DATASET = "multihop_rag"
METHOD = "graphrag"
SHARD_ROOT = FRESH / "work" / "slice4"


def cell_dir(cell: str) -> Path:
    return FRESH / "cells" / DATASET / "graphrag_nograph" / cell


def work_dir(cell: str, shard: int, shards: int, limit: int | None = None) -> Path:
    suffix = f"-limit{limit}" if limit else ""
    return SHARD_ROOT / f"graphoff-{cell}-s{shard}-of-{shards}{suffix}"


def source_records():
    from dataset import get_source

    return get_source(DATASET)


def indices_for(cell: str) -> list[int]:
    questions = json.loads((FRESH / "questions.json").read_text())
    if cell == "new500":
        return list(questions["multihop_rag"]["new500"])
    if cell != "earlier250":
        raise SystemExit(f"unknown graph-off cell {cell}")
    cache = SHARD_ROOT / "earlier250-indices.json"
    if cache.exists():
        return json.loads(cache.read_text())
    earlier = json.loads((ROOT / "runs/final500/questions.json").read_text())["multihop_rag"]["all500"]
    source = source_records()
    wanted = {"inference_query", "null_query"}
    indices = [
        index
        for index in earlier
        if getattr(source.load_record(index), "question_type", None) in wanted
    ]
    if len(indices) != 250:
        raise SystemExit(f"earlier250 has {len(indices)} questions, expected 250")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(indices))
    return indices


def read_saved(path: Path):
    import benchmark

    if not path.exists():
        return []
    return [
        benchmark.SavedRetrieval.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def shard_status(path: Path, stage: str, progress: str, error: str = "none") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "stage": stage,
        "progress": progress,
        "last_error": error,
        "updated": datetime.now(UTC).isoformat(),
    }, indent=1))


def prepare_graphoff() -> None:
    prepare_relay_high()
    patch_graph_index_for_existing_medium_index()
    os.environ["RECRAG_AGENT_NO_GRAPH"] = "1"
    os.environ.pop("RECRAG_RUN_NAMESPACE", None)
    os.environ.pop("RECRAG_BUILD_SERVICE_TIER", None)

    import graphrag_retrieval

    if not graphrag_retrieval.no_graph_agent():
        raise RuntimeError("RECRAG_AGENT_NO_GRAPH did not enable the no-graph agent")

    def refuse_build(*args, **kwargs):
        raise RuntimeError("Graph not found: refusing to build a new one.")

    graphrag_retrieval.GraphRAG.construct = refuse_build  # type: ignore[method-assign]


def retrieve(cell: str, shard: int, shards: int, limit: int | None) -> None:
    prepare_graphoff()
    os.environ["RECRAG_CONCURRENCY"] = str(shards)

    import benchmark
    from cost import metering_builds, measure, unmetered
    from dataset import get_source

    indices = indices_for(cell)[shard::shards]
    if limit:
        indices = indices[:limit]
    if not indices:
        raise SystemExit("empty shard")
    out = work_dir(cell, shard, shards, limit)
    out.mkdir(parents=True, exist_ok=True)
    settings = benchmark.Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))
    retrieval_path = out / "retrieval.jsonl"
    status_path = out / "status.json"
    done = {row.record_id for row in read_saved(retrieval_path)}
    shard_status(status_path, "running", f"{len(done)}/{len(indices)} resumed")

    source = get_source(DATASET)
    selected = [source.load_record(index) for index in indices]
    pages = selected[0].pages
    documents = benchmark.split_pages(pages)
    corpus_key = sha256("\n\n".join(documents).encode()).hexdigest()
    index_dir = (
        ROOT
        / "runs"
        / METHOD
        / "indexes"
        / benchmark.index_key(METHOD, DATASET, corpus_key, settings)  # type: ignore[arg-type]
    )
    marker = index_dir / "graph.complete"
    if not marker.exists():
        raise SystemExit(f"No complete graph at {index_dir}; refusing to build.")

    attempts = int(os.environ.get("RECRAG_QUESTION_ATTEMPTS", benchmark.QUESTION_ATTEMPTS))
    consecutive_failures = 0
    with metering_builds(settings.pricing) as build_cost:
        with benchmark.method_setup(METHOD)(settings, index_dir, DATASET) as pipeline:
            search = partial(
                benchmark.search_method,
                method=METHOD,
                pipeline=pipeline,
                documents=documents,
                pages=pages,
                corpus_key=corpus_key,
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
                        except Exception as exc:  # noqa: BLE001 - benchmark records non-transient failures
                            if embedding_credits_exhausted(exc):
                                shard_status(status_path, "failed", f"{position}/{len(indices)}", "OpenAI embedding credits exhausted")
                                raise
                            cooldown = relay_reset_seconds(exc)
                            if cooldown is not None:
                                shard_status(status_path, "running", f"{len(done)}/{len(indices)}; Relay cooldown {cooldown}s")
                                print(f"Relay cooldown: sleeping {cooldown}s before retrying {record.id}", flush=True)
                                time.sleep(cooldown)
                                continue
                            failures.append(
                                benchmark.FailedAttempt(error=repr(exc)[:500], seconds=time.perf_counter() - started)
                            )
                            retrieval = None
                            attempt += 1
                            continue
                        retrieval.retrieval_seconds = time.perf_counter() - started - retrieval.construction_seconds
                        break
                failed = retrieval is None
                consecutive_failures = consecutive_failures + 1 if failed else 0
                saved = benchmark.SavedRetrieval(
                    method=METHOD,
                    dataset=DATASET,
                    record_id=record.id,
                    question_type=getattr(record, "question_type", None),
                    question=record.question,
                    canonical_answer=record.answer,
                    expected_answers=list(record.answer_aliases()),
                    supporting_sentences=list(record.supporting_sentences()),
                    retrieval=retrieval
                    or benchmark.RetrievedContext(passages=[], scores=[], construction_seconds=0, retrieval_seconds=0),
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
                    complexity=getattr(record, "complexity", None),
                    corpus_sha256=corpus_key,
                    retrieval_error=failures[-1].error if failed else None,
                    failed_attempts=failures,
                    started_at=started_at,
                    concurrency=shards,
                )
                with retrieval_path.open("a", encoding="utf-8") as file:
                    file.write(saved.model_dump_json() + "\n")
                done.add(record.id)
                shard_status(status_path, "running", f"{len(done)}/{len(indices)}")
                print(f"graphoff {cell} shard {shard}: saved retrieval for {record.id}", flush=True)
                if consecutive_failures >= benchmark.MAX_CONSECUTIVE_FAILURES:
                    shard_status(status_path, "failed", f"{len(done)}/{len(indices)}", saved.retrieval_error or "repeated failures")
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
    if len(done) != len(indices):
        shard_status(status_path, "failed", f"{len(done)}/{len(indices)}", "incomplete shard")
        raise SystemExit(1)
    shard_status(status_path, "done", f"{len(done)}/{len(indices)}")
    print("RETRIEVAL", retrieval_path, flush=True)


def merge(cell: str, shards: int) -> None:
    prepare_graphoff()
    import benchmark

    indices = indices_for(cell)
    expected_ids = {source_records().load_record(index).id for index in indices}
    rows = []
    shard_paths = []
    for shard in range(shards):
        path = work_dir(cell, shard, shards) / "retrieval.jsonl"
        shard_paths.append(str(path.relative_to(COMMON_ROOT)))
        rows.extend(read_saved(path))
    by_id = {}
    for row in rows:
        if row.record_id in by_id:
            raise SystemExit(f"duplicate row for {row.record_id}")
        by_id[row.record_id] = row
    if set(by_id) != expected_ids:
        missing = sorted(expected_ids - set(by_id))
        extra = sorted(set(by_id) - expected_ids)
        raise SystemExit(f"merged rows differ: missing {missing[:5]} ({len(missing)}), extra {extra[:5]} ({len(extra)})")
    ordered = [by_id[source_records().load_record(index).id] for index in indices]
    out = cell_dir(cell)
    out.mkdir(parents=True, exist_ok=True)
    retrieval_text = "".join(row.model_dump_json() + "\n" for row in ordered)
    retrieval_path = out / "retrieval.jsonl"
    if retrieval_path.exists() and retrieval_path.read_text() != retrieval_text:
        raise SystemExit(f"{retrieval_path} exists with different content; refusing to overwrite")
    retrieval_path.write_text(retrieval_text)
    settings = benchmark.Settings.model_validate(tomllib.loads((FRESH / "config.relay.toml").read_text()))
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))
    (out / "slice4.json").write_text(json.dumps({
        "method": "graphrag",
        "variant": "RECRAG_AGENT_NO_GRAPH=1",
        "cell": cell,
        "questions": len(ordered),
        "shards": shard_paths,
        "reasoning_effort": "high",
        "relay": True,
    }, indent=1))
    print("MERGED", retrieval_path, len(ordered), flush=True)


def answer(cell: str) -> None:
    prepare_graphoff()
    import benchmark

    path = cell_dir(cell) / "retrieval.jsonl"
    benchmark.answer_saved(path)
    print("ANSWERED", path.parent / "results.jsonl", flush=True)


def rows_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify(cell: str) -> dict:
    path = cell_dir(cell)
    retrieval = rows_jsonl(path / "retrieval.jsonl")
    results = rows_jsonl(path / "results.jsonl")
    expected = len(indices_for(cell))
    cypher = sum(
        1
        for row in retrieval
        for step in row.get("retrieval", {}).get("trace", [])
        if step.get("tool") == "cypher_search"
    )
    answer_reasoning = []
    for row in results:
        calls = (row.get("question_cost") or {}).get("calls", [])
        if row.get("answer") and calls and calls[-1].get("kind") == "responses":
            answer_reasoning.append(calls[-1].get("reasoning_tokens", 0))
    report = {
        "cell": cell,
        "expected": expected,
        "retrieval_rows": len(retrieval),
        "unique_retrieval_ids": len({row["record_id"] for row in retrieval}),
        "result_rows": len(results),
        "answered_nonempty": sum(bool(row.get("answer")) for row in results),
        "retrieval_errors": sum(bool(row.get("retrieval_error")) for row in retrieval),
        "answer_failures": sum(not row.get("answer") and not row.get("retrieval_error") for row in results),
        "cypher_calls": cypher,
        "answer_reasoning_median": median(answer_reasoning) if answer_reasoning else None,
        "answer_reasoning_zero": sum(value == 0 for value in answer_reasoning),
        "answer_reasoning_count": len(answer_reasoning),
        "settings_reasoning": json.loads((path / "settings.json").read_text())["llm"]["reasoning_effort"]
        if (path / "settings.json").exists() else None,
    }
    report["complete"] = (
        report["retrieval_rows"] == expected
        and report["unique_retrieval_ids"] == expected
        and report["answered_nonempty"] + report["retrieval_errors"] == expected
        and cypher == 0
        and report["settings_reasoning"] == "high"
    )
    (path / "slice4_verify.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


def main() -> None:
    command = sys.argv[1]
    cell = sys.argv[2]
    try:
        if command == "retrieve":
            retrieve(cell, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None)
        elif command == "merge":
            merge(cell, int(sys.argv[3]))
        elif command == "answer":
            answer(cell)
        elif command == "verify":
            verify(cell)
        else:
            raise SystemExit(f"unknown command {command}")
    except Exception as exc:  # noqa: BLE001 - status must name the failure
        write_slice_status("failed", f"slice4 graphoff {command} {cell}", repr(exc)[:400])
        raise


if __name__ == "__main__":
    main()

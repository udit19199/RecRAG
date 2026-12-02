"""Slice 3: Agentic Hybrid RAG cells for the 500 fresh MultiHop-RAG questions.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py retrieve SHARD SHARDS [LIMIT]
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py merge SHARDS
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py build
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py answer
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py verify
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice3_graphrag.py drive

The live agent is the frozen final500 path: ontology-guided construction already
present in Neo4j, agentic retrieval, and ten passages sent. Retrieval shards are
intermediate and resumable; merge writes cells/multihop_rag/graphrag/k10.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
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

from slice4_common import (
    FRESH,
    embedding_credits_exhausted,
    patch_graph_index_for_existing_medium_index,
    prepare_relay_high,
    relay_reset_seconds,
)

DATASET = "multihop_rag"
METHOD = "graphrag"
CELL_KS = (10, 20, 50, 100)
SHARD_ROOT = FRESH / "work/slice3"
STATUS = FRESH / "status/slice3.md"
QUESTION_IDS = json.loads((FRESH / "questions.json").read_text())["multihop_rag"][
    "new500"
]


def write_status(stage: str, progress: str, error: str = "none") -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    STATUS.write_text(text)
    run_status = STATUS.parent / "slice3-run/STATUS.md"
    run_status.parent.mkdir(parents=True, exist_ok=True)
    run_status.write_text(text)


def cell_dir(k: int) -> Path:
    return FRESH / "cells" / DATASET / METHOD / f"k{k}"


def work_dir(shard: int, shards: int, limit: int | None = None) -> Path:
    suffix = f"-limit{limit}" if limit else ""
    return SHARD_ROOT / f"graphrag-s{shard}-of-{shards}{suffix}"


def read_saved(path: Path):
    import benchmark

    if not path.exists():
        return []
    return [
        benchmark.SavedRetrieval.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def lines(path: Path) -> int:
    return (
        sum(1 for line in path.read_text().splitlines() if line.strip())
        if path.exists()
        else 0
    )


def infrastructure_error(text: str | None) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "server_is_overloaded",
            "auth_unavailable",
            "model_cooldown",
            "route_rate_limit_exceeded",
        )
    )


def final_saved_row(row) -> bool:
    return not row.retrieval_error or not infrastructure_error(row.retrieval_error)


def relay_retry_seconds(exc: BaseException) -> int | None:
    cooldown = relay_reset_seconds(exc)
    if cooldown is not None:
        return cooldown
    return 600 if infrastructure_error(str(exc)) else None


def completed_count(path: Path) -> int:
    if not path.exists():
        return 0
    done = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        error = row.get("retrieval_error")
        if not error or not infrastructure_error(error):
            done.add(row["record_id"])
    return len(done)


def prepare_live_agent() -> None:
    prepare_relay_high()
    patch_graph_index_for_existing_medium_index()
    os.environ.pop("RECRAG_AGENT_NO_GRAPH", None)
    os.environ.pop("RECRAG_RUN_NAMESPACE", None)
    os.environ.pop("RECRAG_BUILD_SERVICE_TIER", None)

    import graphrag_retrieval

    if graphrag_retrieval.no_graph_agent():
        raise RuntimeError("RECRAG_AGENT_NO_GRAPH must be unset for the graph-on agent")

    def refuse_build(*args, **kwargs):
        raise RuntimeError("Graph not found: refusing to build a new one.")

    graphrag_retrieval.GraphRAG.construct = refuse_build  # type: ignore[method-assign]

    from rag_retrieval import ResponsesLLM

    if not getattr(ResponsesLLM.infer, "_slice3_transient_retry", False):
        original_infer = ResponsesLLM.infer

        def infer_with_transient_retry(
            self, messages, *, max_output_tokens: int = 4096
        ):
            for attempt in range(20):
                try:
                    return original_infer(
                        self, messages, max_output_tokens=max_output_tokens
                    )
                except Exception as exc:
                    seconds = relay_retry_seconds(exc)
                    if seconds is None or attempt == 19:
                        raise
                    print(
                        "Relay transient failure: "
                        f"sleeping {seconds}s before retrying the answer",
                        flush=True,
                    )
                    time.sleep(seconds)

        infer_with_transient_retry._slice3_transient_retry = True  # type: ignore[attr-defined]
        ResponsesLLM.infer = infer_with_transient_retry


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
    )


def retrieve(shard: int, shards: int, limit: int | None) -> None:
    prepare_live_agent()
    os.environ["RECRAG_CONCURRENCY"] = str(shards)

    import benchmark
    from cost import measure, metering_builds, unmetered
    from dataset import get_source

    indices = QUESTION_IDS[shard::shards]
    if limit:
        indices = indices[:limit]
    if not indices:
        raise SystemExit("empty shard")
    out = work_dir(shard, shards, limit)
    out.mkdir(parents=True, exist_ok=True)
    settings = benchmark.Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))
    retrieval_path = out / "retrieval.jsonl"
    status_path = out / "status.json"
    done = {row.record_id for row in read_saved(retrieval_path) if final_saved_row(row)}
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
    if not (index_dir / "graph.complete").exists():
        write_status(
            "failed", "checking the existing graph", f"No complete graph at {index_dir}"
        )
        raise SystemExit(f"No complete graph at {index_dir}; refusing to build.")

    attempts = int(
        os.environ.get("RECRAG_QUESTION_ATTEMPTS", benchmark.QUESTION_ATTEMPTS)
    )
    consecutive_failures = 0
    with (
        metering_builds(settings.pricing) as build_cost,
        benchmark.method_setup(METHOD)(settings, index_dir, DATASET) as pipeline,
    ):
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
                while True:
                    try:
                        search(benchmark.WARMUP_QUESTION)
                        break
                    except Exception as exc:
                        cooldown = relay_retry_seconds(exc)
                        if cooldown is None:
                            raise
                        shard_status(
                            status_path,
                            "running",
                            f"{len(done)}/{len(indices)}; warmup Relay cooldown {cooldown}s",
                        )
                        print(
                            f"Relay cooldown: sleeping {cooldown}s before warmup",
                            flush=True,
                        )
                        time.sleep(cooldown)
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
                    except Exception as exc:
                        if embedding_credits_exhausted(exc):
                            message = "OpenAI embedding credits exhausted"
                            shard_status(
                                status_path,
                                "failed",
                                f"{position}/{len(indices)}",
                                message,
                            )
                            write_status(
                                "blocked",
                                f"live retrieval stopped in shard {shard}",
                                message,
                            )
                            raise
                        cooldown = relay_retry_seconds(exc)
                        if cooldown is not None:
                            shard_status(
                                status_path,
                                "running",
                                f"{len(done)}/{len(indices)}; Relay cooldown {cooldown}s",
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
                        time.perf_counter() - started - retrieval.construction_seconds
                    )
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
            print(
                f"graphrag shard {shard}: saved retrieval for {record.id}",
                flush=True,
            )
            if consecutive_failures >= benchmark.MAX_CONSECUTIVE_FAILURES:
                shard_status(
                    status_path,
                    "failed",
                    f"{len(done)}/{len(indices)}",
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
    if len(done) != len(indices):
        shard_status(
            status_path, "failed", f"{len(done)}/{len(indices)}", "incomplete shard"
        )
        raise SystemExit(1)
    shard_status(status_path, "done", f"{len(done)}/{len(indices)}")
    print("RETRIEVAL", retrieval_path, flush=True)


def merge(shards: int) -> None:
    prepare_live_agent()
    import benchmark
    from dataset import get_source

    source = get_source(DATASET)
    expected_ids = [source.load_record(index).id for index in QUESTION_IDS]
    rows = []
    shard_paths = []
    for shard in range(shards):
        path = work_dir(shard, shards) / "retrieval.jsonl"
        shard_paths.append(str(path.relative_to(ROOT)))
        rows.extend(read_saved(path))
    by_id = {}
    for row in rows:
        earlier = by_id.get(row.record_id)
        if earlier is not None and not infrastructure_error(earlier.retrieval_error):
            raise SystemExit(f"duplicate finished row for {row.record_id}")
        by_id[row.record_id] = row
    if set(by_id) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(by_id))
        extra = sorted(set(by_id) - set(expected_ids))
        raise SystemExit(
            f"merged rows differ: missing {missing[:5]} ({len(missing)}), extra {extra[:5]} ({len(extra)})"
        )
    ordered = [by_id[record_id] for record_id in expected_ids]
    infrastructure_failures = [
        row.record_id for row in ordered if infrastructure_error(row.retrieval_error)
    ]
    if infrastructure_failures:
        raise SystemExit(
            "infrastructure failures still need retries: "
            f"{infrastructure_failures[:5]} ({len(infrastructure_failures)})"
        )
    out = cell_dir(10)
    out.mkdir(parents=True, exist_ok=True)
    retrieval_text = "".join(row.model_dump_json() + "\n" for row in ordered)
    retrieval_path = out / "retrieval.jsonl"
    if retrieval_path.exists() and retrieval_path.read_text() != retrieval_text:
        raise SystemExit(
            f"{retrieval_path} exists with different content; refusing to overwrite"
        )
    retrieval_path.write_text(retrieval_text)
    settings = benchmark.Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )
    (out / "settings.json").write_text(settings.model_dump_json(indent=2))
    (out / "slice3.json").write_text(
        json.dumps(
            {
                "method": METHOD,
                "variant": "graph on, agentic retrieval",
                "questions": len(ordered),
                "shards": shard_paths,
                "reasoning_effort": "high",
                "relay": True,
            },
            indent=1,
        )
    )
    print("MERGED", retrieval_path, len(ordered), flush=True)


def at_k(row, passages: list[str], scores: list[float], k: int, tool: str):
    from cost import QuestionCost

    return row.model_copy(
        update={
            "retrieval": row.retrieval.model_copy(
                update={
                    "passages": passages,
                    "scores": scores,
                    "evidence": [],
                    "trace": [{"tool": tool}],
                }
            ),
            "question_cost": QuestionCost(),
            "llm_usage": [],
            "options": row.options.model_copy(update={"top_k": k}),
        }
    )


def agent_fill(agent, normal, k: int):
    passages = list(agent.retrieval.passages)
    scores = [0.0] * len(passages)
    seen = set(passages)
    for passage, score in zip(
        normal.retrieval.passages, normal.retrieval.scores, strict=True
    ):
        if len(passages) == k:
            break
        if passage not in seen:
            passages.append(passage)
            scores.append(score)
            seen.add(passage)
    return at_k(agent, passages, scores, k, f"agent_r1_then_top{k}_fill")


def write_cell(path: Path, settings_text: str, rows) -> None:
    path.mkdir(parents=True, exist_ok=True)
    settings_path = path / "settings.json"
    if settings_path.exists() and settings_path.read_text() != settings_text:
        raise SystemExit(
            f"{settings_path} exists with other content; refusing to overwrite"
        )
    settings_path.write_text(settings_text)
    text = "".join(row.model_dump_json() + "\n" for row in rows)
    retrieval = path / "retrieval.jsonl"
    if retrieval.exists() and retrieval.read_text() != text:
        raise SystemExit(
            f"{retrieval} exists with other content; refusing to overwrite"
        )
    retrieval.write_text(text)


def build() -> None:
    prepare_live_agent()
    import benchmark

    agents = {
        row.record_id: row for row in read_saved(cell_dir(10) / "retrieval.jsonl")
    }
    if len(agents) != len(QUESTION_IDS):
        write_status(
            "blocked",
            "building K=20/50/100",
            f"live agent k10 has {len(agents)}/{len(QUESTION_IDS)} rows",
        )
        raise SystemExit(f"live agent k10 has {len(agents)}/{len(QUESTION_IDS)} rows")
    settings = benchmark.Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )
    checks = {}
    for k in (20, 50, 100):
        normal_path = FRESH / "cells" / DATASET / f"rag/k{k}/retrieval.jsonl"
        if not normal_path.exists():
            write_status(
                "blocked",
                "building K=20/50/100",
                f"Normal RAG k{k} retrieval.jsonl is missing",
            )
            raise SystemExit(
                f"Normal RAG k{k} retrieval.jsonl is missing; slice 1 must write it first"
            )
        normal = {row.record_id: row for row in read_saved(normal_path)}
        missing = sorted(set(agents) - set(normal))
        if missing:
            raise SystemExit(
                f"Normal RAG k{k} lacks {len(missing)} agent questions, first {missing[:5]}"
            )
        cell_settings = settings.model_copy(deep=True)
        if k == 20:
            cell_settings.llm.reasoning_effort = "medium"
        settings_text = cell_settings.model_dump_json(indent=2)
        built = [
            agent_fill(agents[record_id], normal[record_id], k) for record_id in agents
        ]
        checks[f"k{k}"] = {
            "questions": len(built),
            "agent_failed": sum(bool(row.retrieval_error) for row in built),
            "fewer_than_k_items": sum(
                len(row.retrieval.passages) < k
                for row in built
                if not row.retrieval_error
            ),
        }
        write_cell(cell_dir(k), settings_text, built)
    (FRESH / "status/slice3_build_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1), flush=True)


def progress(path: Path) -> tuple[int, int, int]:
    retrieval = [
        json.loads(line)
        for line in (path / "retrieval.jsonl").read_text().splitlines()
        if line.strip()
    ]
    upstream_failed = {
        row["record_id"] for row in retrieval if row.get("retrieval_error")
    }
    results_path = path / "results.jsonl"
    results = [
        json.loads(line)
        for line in (
            results_path.read_text().splitlines() if results_path.exists() else []
        )
        if line.strip()
    ]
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


def answer() -> None:
    prepare_live_agent()
    os.environ["RECRAG_ANSWER_WORKERS"] = "3"
    import benchmark

    for k in CELL_KS:
        path = cell_dir(k)
        if not (path / "retrieval.jsonl").exists():
            write_status("blocked", "answering cells", f"{path} is not built")
            raise SystemExit(f"{path} is not built")
        write_status(
            "running",
            f"answering graphrag k{k}: {progress(path)[0]}/{progress(path)[1]}",
        )
        stop_heartbeat = threading.Event()

        def answer_heartbeat(
            stop_event: threading.Event = stop_heartbeat,
            cell: Path = path,
            cell_k: int = k,
        ) -> None:
            while not stop_event.wait(60):
                write_status(
                    "running",
                    "answering graphrag "
                    f"k{cell_k}: {lines(cell / 'results.jsonl')}/{lines(cell / 'retrieval.jsonl')}",
                )

        heartbeat = threading.Thread(target=answer_heartbeat, daemon=True)
        heartbeat.start()
        try:
            benchmark.answer_saved(path / "retrieval.jsonl")
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=2)
        answered, total, failures = progress(path)
        if answered != total:
            write_status(
                "failed",
                f"answering graphrag k{k}",
                f"{total - answered} unanswered, {failures} failed",
            )
            raise SystemExit(1)
    write_status("running", "all four graphrag cells answered")


def rows_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def verify() -> dict:
    report = {}
    for k in CELL_KS:
        path = cell_dir(k)
        retrieval = rows_jsonl(path / "retrieval.jsonl")
        results = rows_jsonl(path / "results.jsonl")
        reasoning = []
        for row in results:
            calls = (row.get("question_cost") or {}).get("calls", [])
            if row.get("answer") and calls and calls[-1].get("kind") == "responses":
                reasoning.append(calls[-1].get("reasoning_tokens", 0))
        item = {
            "expected": len(QUESTION_IDS),
            "retrieval_rows": len(retrieval),
            "unique_retrieval_ids": len({row["record_id"] for row in retrieval}),
            "result_rows": len(results),
            "answered_nonempty": sum(bool(row.get("answer")) for row in results),
            "retrieval_errors": sum(
                bool(row.get("retrieval_error")) for row in retrieval
            ),
            "answer_failures": sum(
                not row.get("answer") and not row.get("retrieval_error")
                for row in results
            ),
            "answer_reasoning_median": median(reasoning) if reasoning else None,
            "answer_reasoning_zero": sum(value == 0 for value in reasoning),
            "answer_reasoning_count": len(reasoning),
            "settings_reasoning": json.loads((path / "settings.json").read_text())[
                "llm"
            ]["reasoning_effort"]
            if (path / "settings.json").exists()
            else None,
            "expected_reasoning": "medium" if k == 20 else "high",
        }
        item["complete"] = (
            item["retrieval_rows"] == len(QUESTION_IDS)
            and item["unique_retrieval_ids"] == len(QUESTION_IDS)
            and item["answered_nonempty"] + item["retrieval_errors"]
            == len(QUESTION_IDS)
            and item["settings_reasoning"] == item["expected_reasoning"]
        )
        report[f"k{k}"] = item
    report["complete"] = all(item["complete"] for item in report.values())
    out = FRESH / "status/slice3_verify.json"
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return report


def command(args: list[str]) -> list[str]:
    return [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "runs/fresh500/scripts/slice3_graphrag.py"),
        *args,
    ]


def precheck() -> dict:
    report_path = FRESH / "status/slice3_reasoning_check.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        if report.get("passed"):
            write_status(
                "running",
                "reasoning precheck already passed: "
                f"median {report['median']}, zero {report['zero']}/{report['answers']}",
            )
            return report
    shards = 3
    limits = {0: 3, 1: 1, 2: 1}
    logs = SHARD_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    processes = []
    for shard, limit in limits.items():
        log = logs / f"precheck-s{shard}.log"
        output = log.open("a")
        process = subprocess.Popen(
            command(["retrieve", str(shard), str(shards), str(limit)]),
            cwd=ROOT,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONPATH": "."},
        )
        processes.append((process, output, log, shard))
    write_status(
        "running", "Relay-high reasoning precheck: live retrieval for 5 questions"
    )
    while any(process.poll() is None for process, _, _, _ in processes):
        counts = [
            lines(work_dir(shard, shards, limits[shard]) / "retrieval.jsonl")
            for shard in limits
        ]
        write_status("running", f"reasoning precheck retrieval {sum(counts)}/5")
        time.sleep(30)
    for process, output, log, shard in processes:
        output.close()
        if process.returncode:
            tail = (
                "\n".join(log.read_text(errors="replace").splitlines()[-8:])[:1000]
                if log.exists()
                else ""
            )
            write_status(
                "failed",
                f"reasoning precheck shard {shard} failed",
                tail or f"exit {process.returncode}",
            )
            raise SystemExit(1)
    smoke = SHARD_ROOT / "reasoning-precheck"
    smoke.mkdir(parents=True, exist_ok=True)
    inputs = [work_dir(shard, shards, limit) for shard, limit in limits.items()]
    rows = [
        line
        for path in inputs
        for line in (path / "retrieval.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if len(rows) != 5:
        write_status(
            "failed", "reasoning precheck", f"{len(rows)} retrieval rows, expected 5"
        )
        raise SystemExit(1)
    (smoke / "retrieval.jsonl").write_text("".join(line + "\n" for line in rows))
    (smoke / "settings.json").write_text((inputs[0] / "settings.json").read_text())
    prepare_live_agent()
    import benchmark

    benchmark.answer_saved(smoke / "retrieval.jsonl")
    results = rows_jsonl(smoke / "results.jsonl")
    reasoning = []
    for row in results:
        calls = (row.get("question_cost") or {}).get("calls", [])
        if row.get("answer") and calls and calls[-1].get("kind") == "responses":
            reasoning.append(calls[-1].get("reasoning_tokens", 0))
    zero = sum(value == 0 for value in reasoning)
    report = {
        "answers": len(results),
        "reasoning_tokens": reasoning,
        "median": median(reasoning) if reasoning else 0,
        "zero": zero,
        "zero_share": zero / len(reasoning) if reasoning else 1,
    }
    report["passed"] = (
        bool(reasoning) and report["median"] > 0 and report["zero_share"] < 0.1
    )
    (FRESH / "status/slice3_reasoning_check.json").write_text(
        json.dumps(report, indent=1)
    )
    if not report["passed"]:
        write_status(
            "failed", "Relay-high reasoning precheck failed", json.dumps(report)
        )
        raise SystemExit(1)
    write_status(
        "running",
        f"reasoning precheck passed: median {report['median']}, zero {zero}/{len(reasoning)}",
    )
    return report


def drive() -> None:
    precheck()
    shards = 3
    logs = SHARD_ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch_shard(shard: int, restarts: int = 0) -> dict:
        log = logs / f"retrieve-s{shard}.log"
        output = log.open("a")
        try:
            process = subprocess.Popen(
                command(["retrieve", str(shard), str(shards)]),
                cwd=ROOT,
                stdout=output,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": "."},
            )
        finally:
            output.close()
        return {
            "process": process,
            "log": log,
            "shard": shard,
            "restarts": restarts,
        }

    states = [launch_shard(shard) for shard in range(shards)]
    write_status(
        "running", f"live Agentic Hybrid RAG retrieval: {shards} shards launched"
    )
    while True:
        counts = [
            completed_count(work_dir(shard, shards) / "retrieval.jsonl")
            for shard in range(shards)
        ]
        write_status(
            "running",
            f"live retrieval {'+'.join(map(str, counts))} = {sum(counts)}/500",
        )
        active = False
        failure = None
        for index, state in enumerate(states):
            returncode = state["process"].poll()
            if returncode is None:
                active = True
                continue
            shard = state["shard"]
            expected = len(QUESTION_IDS[shard::shards])
            if counts[shard] == expected:
                continue
            if returncode and state["restarts"] < 2:
                state["restarts"] += 1
                write_status(
                    "running",
                    f"retrieval shard {shard} exited {returncode}; "
                    f"restarting from {counts[shard]}/{expected} saved rows",
                )
                states[index] = launch_shard(shard, state["restarts"])
                active = True
                continue
            failure = (state, returncode)
        if failure:
            state, returncode = failure
            for other in states:
                if other["process"].poll() is None:
                    other["process"].terminate()
            time.sleep(2)
            for other in states:
                if other["process"].poll() is None:
                    other["process"].kill()
            log = state["log"]
            tail = (
                "\n".join(log.read_text(errors="replace").splitlines()[-8:])[:1000]
                if log.exists()
                else ""
            )
            write_status(
                "failed",
                f"retrieval shard {state['shard']} failed",
                tail or f"exit {returncode}",
            )
            raise SystemExit(1)
        if not active:
            break
        time.sleep(60)
    write_status("running", "live retrieval complete; merging")
    subprocess.run(
        command(["merge", str(shards)]),
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    write_status("running", "building K=20/50/100")
    subprocess.run(
        command(["build"]), cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": "."}
    )
    subprocess.run(
        command(["answer"]), cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": "."}
    )
    report = verify()
    write_status(
        "done" if report["complete"] else "failed", "slice 3 verification finished"
    )


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    command_name = sys.argv[1]
    if command_name == "retrieve":
        retrieve(
            int(sys.argv[2]),
            int(sys.argv[3]),
            int(sys.argv[4]) if len(sys.argv) > 4 else None,
        )
    elif command_name == "merge":
        merge(int(sys.argv[2]))
    elif command_name == "build":
        build()
    elif command_name == "answer":
        answer()
    elif command_name == "verify":
        verify()
    elif command_name == "drive":
        drive()
    else:
        raise SystemExit(f"unknown command {command_name}")


if __name__ == "__main__":
    main()

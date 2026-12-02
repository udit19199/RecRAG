"""Slice 6 graph-off agent cells.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice6_nograph.py retrieve CELL SHARD SHARDS [LIMIT]
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice6_nograph.py merge CELL SHARDS
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice6_nograph.py answer CELL
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice6_nograph.py verify CELL

CELL is new500 or earlier250. Retrieval shards are intermediate and resumable;
merge writes the required cell under runs/fresh500/cells, and answer uses
benchmark.answer_saved unchanged apart from Relay cooldown retries.
"""

from __future__ import annotations

import json
import os
import subprocess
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

from slice4_common import (
    FRESH,
    embedding_credits_exhausted,
    patch_graph_index_for_existing_medium_index,
    prepare_relay_high,
    relay_reset_seconds,
)

DATASET = "multihop_rag"
METHOD = "graphrag"
SHARD_ROOT = FRESH / "work" / "slice6"
STATUS = FRESH / "status/slice6.md"
RUN_STATUS = FRESH / "status/slice6-run"
LOGS = SHARD_ROOT / "logs"


def write_status(stage: str, progress: str, error: str = "none") -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    STATUS.write_text(text)
    RUN_STATUS.mkdir(parents=True, exist_ok=True)
    (RUN_STATUS / "STATUS.md").write_text(text)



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


def relay_overload_seconds(exc: BaseException) -> int | None:
    text = str(exc).lower()
    if "server_is_overloaded" in text or "servers are currently overloaded" in text:
        return 120
    return None


def relay_pause_seconds(exc: BaseException) -> int | None:
    return relay_reset_seconds(exc) or relay_overload_seconds(exc)


def patch_answer_overload_cooldown() -> None:
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice6_overload_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(10):
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:
                seconds = relay_overload_seconds(exc)
                if seconds is None or attempt == 9:
                    raise
                print(f"Relay upstream overload: sleeping {seconds}s before retrying the answer", flush=True)
                time.sleep(seconds)

    infer._slice6_overload_cooldown = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def prepare_graphoff() -> None:
    prepare_relay_high()
    patch_answer_overload_cooldown()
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
    from cost import measure, metering_builds, unmetered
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
    if len(done) == len(indices):
        shard_status(status_path, "done", f"{len(done)}/{len(indices)} resumed")
        print("RETRIEVAL", retrieval_path, flush=True)
        return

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
                    except Exception as exc:
                        if embedding_credits_exhausted(exc):
                            shard_status(status_path, "failed", f"{position}/{len(indices)}", "OpenAI embedding credits exhausted")
                            raise
                        cooldown = relay_pause_seconds(exc)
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
        shard_paths.append(str(path.relative_to(ROOT)))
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
    (out / "slice6.json").write_text(json.dumps({
        "method": "graphrag",
        "variant": "RECRAG_AGENT_NO_GRAPH=1",
        "cell": cell,
        "questions": len(ordered),
        "shards": shard_paths,
        "reasoning_effort": "medium",
        "relay": True,
    }, indent=1))
    print("MERGED", retrieval_path, len(ordered), flush=True)


def migrate6(cell: str) -> None:
    """Seed the three-way resume layout from rows already finished in six-way shards."""
    marker_path = SHARD_ROOT / f"{cell}-migration6.json"
    if marker_path.exists():
        print("MIGRATED", marker_path, "already present", flush=True)
        return
    indices = indices_for(cell)
    source = source_records()
    id_for = {index: source.load_record(index).id for index in indices}
    rows = {}
    for shard in range(6):
        for row in read_saved(work_dir(cell, shard, 6) / "retrieval.jsonl"):
            if row.record_id in rows:
                raise SystemExit(f"duplicate saved row for {row.record_id} in the six-way shards")
            rows[row.record_id] = row
    for shard3 in range(3):
        path = work_dir(cell, shard3, 3) / "retrieval.jsonl"
        if path.exists():
            raise SystemExit(f"{path} already exists; refusing to overwrite resumable rows")
    counts = []
    for shard3 in range(3):
        shard_ids = [id_for[index] for index in indices[shard3::3]]
        shard_rows = [rows[record_id] for record_id in shard_ids if record_id in rows]
        out = work_dir(cell, shard3, 3)
        out.mkdir(parents=True, exist_ok=True)
        (out / "retrieval.jsonl").write_text("".join(row.model_dump_json() + "\n" for row in shard_rows))
        counts.append(len(shard_rows))
    report = {"cell": cell, "rows": sum(counts), "shards": counts, "source_shards": 6, "target_shards": 3}
    marker_path.write_text(json.dumps(report, indent=1))
    print("MIGRATED", json.dumps(report), flush=True)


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


def reasoning_baseline(cell: str) -> dict:
    path = FRESH / "status/slice6_reasoning_baseline.json"
    if not path.exists():
        return {"retrieval_high_rows": [], "answer_high_rows": []}
    data = json.loads(path.read_text())
    return data.get("cells", {}).get(cell, {"retrieval_high_rows": [], "answer_high_rows": []})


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
    baseline = reasoning_baseline(cell)
    high_retrieval_ids = set(baseline.get("retrieval_high_rows", []))
    high_answer_ids = set(baseline.get("answer_high_rows", []))
    answered_nonempty = sum(bool(row.get("answer")) for row in results)
    retrieval_high = sum(row["record_id"] in high_retrieval_ids for row in retrieval)
    answer_high = sum(row["record_id"] in high_answer_ids and bool(row.get("answer")) for row in results)
    report = {
        "cell": cell,
        "expected": expected,
        "retrieval_rows": len(retrieval),
        "unique_retrieval_ids": len({row["record_id"] for row in retrieval}),
        "result_rows": len(results),
        "answered_nonempty": answered_nonempty,
        "retrieval_errors": sum(bool(row.get("retrieval_error")) for row in retrieval),
        "retrieval_high_rows": retrieval_high,
        "retrieval_medium_rows": len(retrieval) - retrieval_high,
        "answer_high_rows": answer_high,
        "answer_medium_rows": answered_nonempty - answer_high,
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
        and report["settings_reasoning"] == "medium"
    )
    (path / "slice6_verify.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report




def lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


def command(args: list[str]) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), *args]


def log_tail(path: Path) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-8:])[:1000] if path.exists() else ""


def launch(args: list[str], log: Path) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    output = log.open("a")
    env = {**os.environ, "PYTHONPATH": "."}
    process = subprocess.Popen(command(args), cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=env)
    output.close()
    return process


def run_one(args: list[str], label: str, progress_fn) -> None:
    log = LOGS / f"{label}.log"
    write_status("running", progress_fn())
    process = launch(args, log)
    write_status("running", f"{progress_fn()} (pid {process.pid})")
    while process.poll() is None:
        time.sleep(30)
        write_status("running", f"{progress_fn()} (pid {process.pid})")
    if process.returncode:
        raise RuntimeError(f"{label} failed with exit {process.returncode}: {log_tail(log)}")


def record_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["record_id"] for line in path.read_text().splitlines() if line.strip()}


def retrieval_progress(cell: str, total: int, shards: int):
    def progress() -> str:
        paths = [work_dir(cell, shard, shards) / "retrieval.jsonl" for shard in range(shards)]
        counts = [lines(path) for path in paths]
        ids = set().union(*(record_ids(path) for path in paths))
        high = len(ids & set(reasoning_baseline(cell).get("retrieval_high_rows", [])))
        return (
            f"graph-off {cell} retrieval {'+'.join(map(str, counts))} = {sum(counts)}/{total}; "
            f"retrieval rows high {high}, medium {len(ids) - high}"
        )

    return progress


def answer_progress(cell: str, total: int):
    def progress() -> str:
        path = cell_dir(cell) / "results.jsonl"
        ids = record_ids(path)
        high = len(ids & set(reasoning_baseline(cell).get("answer_high_rows", [])))
        return (
            f"graph-off {cell} answering: {lines(path)}/{total} result rows; "
            f"answer rows high {high}, medium {len(ids) - high}"
        )

    return progress


def run_retrieval(cell: str, total: int, shards: int = 3) -> None:
    """Run at most three resumable retrieval shards."""
    progress_fn = retrieval_progress(cell, total, shards)
    pending = list(range(shards))
    active: dict[int, tuple[subprocess.Popen, Path]] = {}
    write_status("running", progress_fn())
    try:
        while pending or active:
            while pending and len(active) < shards:
                shard = pending.pop(0)
                log = LOGS / f"graphoff-{cell}-s{shard}-of-{shards}.log"
                active[shard] = (launch(["retrieve", cell, str(shard), str(shards)], log), log)
            time.sleep(20)
            finished = []
            for shard, (process, log) in active.items():
                code = process.poll()
                if code is None:
                    continue
                finished.append(shard)
                if code:
                    raise RuntimeError(f"retrieval shard {shard} failed with exit {code}: {log_tail(log)}")
            for shard in finished:
                active.pop(shard, None)
            pids = ",".join(str(process.pid) for process, _ in active.values())
            write_status("running", f"{progress_fn()}; pids {pids}")
    except Exception:
        for process, _ in active.values():
            if process.poll() is None:
                process.terminate()
        raise
    counts = [lines(work_dir(cell, shard, shards) / "retrieval.jsonl") for shard in range(shards)]
    if sum(counts) != total:
        raise RuntimeError(f"{cell} retrieval has {sum(counts)}/{total} rows after all shards exited")


def reasoning_report(smoke: Path) -> dict:
    prepare_graphoff()
    import benchmark

    benchmark.answer_saved(smoke / "retrieval.jsonl")
    results = [json.loads(line) for line in (smoke / "results.jsonl").read_text().splitlines() if line.strip()]
    reasoning = []
    for row in results:
        calls = (row.get("question_cost") or {}).get("calls", [])
        if row.get("answer") and calls and calls[-1].get("kind") == "responses":
            reasoning.append(calls[-1].get("reasoning_tokens", 0))
    report = {
        "questions": len(results),
        "median_reasoning_tokens": median(reasoning) if reasoning else 0,
        "zero_reasoning": sum(value == 0 for value in reasoning),
        "zero_share": (sum(value == 0 for value in reasoning) / len(reasoning)) if reasoning else 1,
        "reasoning_tokens": reasoning,
        "passed": len(results) == 5 and len(reasoning) == 5,
    }
    (FRESH / "status/slice6_reasoning_check.json").write_text(json.dumps(report, indent=1))
    if not report["passed"]:
        raise RuntimeError(f"Relay reasoning precheck failed: {report}")
    write_status(
        "running",
        f"reasoning precheck recorded: median {report['median_reasoning_tokens']}, "
        f"zero {report['zero_reasoning']}/{len(reasoning)}",
    )
    return report


def precheck() -> dict:
    write_status("running", "reasoning precheck: live graph-off retrieval for 5 questions")
    tasks = [
        (["retrieve", "new500", "0", "3", "3"], "precheck-s0"),
        (["retrieve", "new500", "1", "3", "1"], "precheck-s1"),
        (["retrieve", "new500", "2", "3", "1"], "precheck-s2"),
    ]
    processes = []
    try:
        for args, label in tasks:
            processes.append((label, launch(args, LOGS / f"{label}.log"), LOGS / f"{label}.log"))
        while any(process.poll() is None for _, process, _ in processes):
            counts = [
                lines(work_dir("new500", 0, 3, 3) / "retrieval.jsonl"),
                lines(work_dir("new500", 1, 3, 1) / "retrieval.jsonl"),
                lines(work_dir("new500", 2, 3, 1) / "retrieval.jsonl"),
            ]
            write_status("running", f"reasoning precheck retrieval {sum(counts)}/5")
            time.sleep(20)
        for label, process, log in processes:
            if process.returncode:
                raise RuntimeError(f"{label} failed with exit {process.returncode}: {log_tail(log)}")
    except Exception:
        for _, process, _ in processes:
            if process.poll() is None:
                process.terminate()
        raise
    smoke = SHARD_ROOT / "reasoning-precheck"
    smoke.mkdir(parents=True, exist_ok=True)
    inputs = [work_dir("new500", 0, 3, 3), work_dir("new500", 1, 3, 1), work_dir("new500", 2, 3, 1)]
    rows = []
    for path in inputs:
        rows.extend((path / "retrieval.jsonl").read_text().splitlines())
    rows = [line for line in rows if line.strip()]
    if len(rows) != 5:
        raise RuntimeError(f"precheck has {len(rows)} retrieval rows, expected 5")
    retrieval_errors = sum(bool(json.loads(line).get("retrieval_error")) for line in rows)
    if retrieval_errors:
        raise RuntimeError(f"precheck has {retrieval_errors} retrieval errors")
    cypher = sum("cypher_search" in line for line in rows)
    if cypher:
        raise RuntimeError(f"precheck rows contain {cypher} cypher_search traces")
    (smoke / "retrieval.jsonl").write_text("".join(line + "\n" for line in rows))
    (smoke / "settings.json").write_text((inputs[0] / "settings.json").read_text())
    run_one(["precheck-answer"], "precheck-answer", lambda: "reasoning precheck: answering 5 smoke rows")
    report = json.loads((FRESH / "status/slice6_reasoning_check.json").read_text())
    if not report.get("passed"):
        raise RuntimeError(f"Relay reasoning precheck failed: {report}")
    return report


def drive() -> dict:
    write_status("running", "starting slice 6 graph-off")
    precheck_report = precheck()
    reports = {}
    for cell, total in (("new500", 500), ("earlier250", 250)):
        run_retrieval(cell, total, 3)
        run_one(["merge", cell, "3"], f"graphoff-{cell}-merge", lambda cell=cell: f"graph-off {cell}: merging shards")
        run_one(["answer", cell], f"graphoff-{cell}-answer", answer_progress(cell, total))
        run_one(["verify", cell], f"graphoff-{cell}-verify", lambda cell=cell: f"graph-off {cell}: verifying")
        reports[cell] = json.loads((cell_dir(cell) / "slice6_verify.json").read_text())
    final = {
        "precheck": precheck_report,
        "cells": reports,
        "complete": all(report["complete"] for report in reports.values()),
    }
    (FRESH / "status/slice6_final.json").write_text(json.dumps(final, indent=1))
    if not final["complete"]:
        raise RuntimeError(f"verification incomplete: {final}")
    mix = "; ".join(
        f"{cell} retrieval high {report['retrieval_high_rows']} medium {report['retrieval_medium_rows']}, "
        f"answers high {report['answer_high_rows']} medium {report['answer_medium_rows']}"
        for cell, report in reports.items()
    )
    write_status("done", f"slice 6 graph-off complete: new500 500/500 and earlier250 250/250, 0 cypher calls; {mix}")
    return final


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "drive":
        try:
            drive()
        except Exception as exc:
            write_status("failed", "slice 6 driver stopped", repr(exc)[:500])
            raise
        return
    if len(sys.argv) > 1 and sys.argv[1] == "precheck-answer":
        try:
            reasoning_report(SHARD_ROOT / "reasoning-precheck")
        except Exception as exc:
            write_status("failed", "slice6 graphoff precheck answer", repr(exc)[:400])
            raise
        return
    command = sys.argv[1]
    cell = sys.argv[2]
    try:
        if command == "retrieve":
            retrieve(cell, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None)
        elif command == "merge":
            merge(cell, int(sys.argv[3]))
        elif command == "migrate6":
            migrate6(cell)
        elif command == "answer":
            answer(cell)
        elif command == "verify":
            verify(cell)
        else:
            raise SystemExit(f"unknown command {command}")
    except Exception as exc:
        write_status("failed", f"slice6 graphoff {command} {cell}", repr(exc)[:400])
        raise


if __name__ == "__main__":
    main()

"""Re-run only the questions whose Cypher lookup returned nothing, with stricter rules.

Paired test: the same questions, the same agent and answer model, one change to the
Cypher prompt. Writes to runs/fresh500/work/cypher_probe/.

  RECRAG_CYPHER_LENIENT=1 PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/cypher_probe.py
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

os.environ.setdefault("RECRAG_CYPHER_LENIENT", "1")

import slice3_graphrag as s3  # noqa: E402

FRESH = ROOT / "runs/fresh500"
DATASET = "multihop_rag"
METHOD = "graphrag"
OUT = FRESH / "work/cypher_probe"


def failing_ids() -> list[str]:
    rows = [json.loads(l) for l in (s3.cell_dir(10) / "retrieval.jsonl").read_text().splitlines() if l.strip()]
    ids = []
    for row in rows:
        for step in row["retrieval"].get("trace") or []:
            if step.get("tool") == "cypher_search" and (step.get("results") == 0 or step.get("status") == "error"):
                ids.append(row["record_id"])
                break
    return ids


def main() -> None:
    s3.prepare_live_agent()
    os.environ["RECRAG_CONCURRENCY"] = "3"

    import benchmark
    from cost import measure, metering_builds, unmetered
    from dataset import get_source

    ids = failing_ids()
    print("questions to re-run", len(ids), flush=True)
    source = get_source(DATASET)
    wanted = set(ids)
    selected = [
        record for index in s3.QUESTION_IDS
        if (record := source.load_record(index)).id in wanted
    ]
    pages = selected[0].pages
    documents = benchmark.split_pages(pages)
    corpus_key = sha256("\n\n".join(documents).encode()).hexdigest()
    settings = benchmark.Settings.model_validate(
        tomllib.loads((FRESH / "config.relay.toml").read_text())
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "settings.json").write_text(settings.model_dump_json(indent=2))
    index_dir = ROOT / "runs" / METHOD / "indexes" / benchmark.index_key(
        METHOD, DATASET, corpus_key, settings
    )
    path = OUT / "retrieval.jsonl"
    done = {json.loads(l)["record_id"] for l in path.read_text().splitlines()} if path.exists() else set()
    todo = [r for r in selected if r.id not in done]
    print("already done", len(done), "todo", len(todo), flush=True)

    with (
        metering_builds(settings.pricing),
        benchmark.method_setup(METHOD)(settings, index_dir, DATASET) as pipeline,
        unmetered(),
    ):
        def one(record):
            started_at = __import__("datetime").datetime.now(__import__("datetime").UTC)
            with measure(settings.pricing) as cost:
                context = benchmark.search_method(
                    record.question,
                    method=METHOD,
                    pipeline=pipeline,
                    documents=documents,
                    pages=pages,
                    corpus_key=corpus_key,
                    indexed_corpora=set(),
                    index_dir=index_dir,
                    top_k=settings.retrieval.top_k,
                )
            return benchmark.SavedRetrieval(
                method=METHOD,
                dataset=DATASET,
                record_id=record.id,
                question_type=getattr(record, "question_type", None),
                question=record.question,
                canonical_answer=record.answer,
                expected_answers=list(record.answer_aliases()),
                supporting_sentences=list(record.supporting_sentences()),
                retrieval=context,
                index_dir=index_dir,
                storage_mb=benchmark.index_size_mb(index_dir),
                llm_usage=[
                    benchmark.Usage(
                        prompt_tokens=call.input_tokens,
                        completion_tokens=call.output_tokens,
                        total_tokens=call.input_tokens + call.output_tokens,
                    )
                    for call in cost.calls
                    if call.kind == "responses"
                ],
                question_cost=cost,
                reasoning_steps=[],
                options=settings.retrieval,
                complexity=None,
                corpus_sha256=corpus_key,
                retrieval_error=None,
                failed_attempts=[],
                started_at=started_at,
                concurrency=3,
            )

        def write(saved) -> None:
            with path.open("a") as f:
                f.write(saved.model_dump_json() + chr(10))
            trace = saved.retrieval.trace or []
            empty = sum(1 for t in trace if t.get("tool") == "cypher_search" and t.get("results") == 0)
            print(saved.record_id, "cypher empty", empty, flush=True)

        write(one(todo[0]))
        with ThreadPoolExecutor(3) as pool:
            for row in pool.map(one, todo[1:]):
                write(row)


if __name__ == "__main__":
    main()

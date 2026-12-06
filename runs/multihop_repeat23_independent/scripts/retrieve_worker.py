from __future__ import annotations

import argparse, json, os, re, sys, threading, time, tomllib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))

import benchmark
import ladder
from benchmark import FailedAttempt, SavedRetrieval, Settings, method_setup
from common import shard_prefix
from cost import measure, metering_builds
from dataset import load_multihop_rag_record
from dotenv import load_dotenv

RUN = ROOT / "runs/multihop_repeat23_independent"
DATASET = "multihop_rag"
NEW500 = json.loads((ROOT / "runs/fresh500/questions.json").read_text())["multihop_rag"]["new500"]
EARLIER500 = json.loads((ROOT / "runs/final500/questions.json").read_text())["multihop_rag"]["all500"]
INFNULL = {"inference_query", "null_query"}


def allow_high() -> None:
    benchmark.LLMSettings.model_fields["reasoning_effort"].annotation = str
    benchmark.LLMSettings.model_rebuild(force=True)
    Settings.model_rebuild(force=True)


def settings(k: int) -> Settings:
    allow_high()
    data = tomllib.loads((ROOT / "runs/fresh500/config.relay.toml").read_text())
    data["llm"]["reasoning_effort"] = "medium"
    data["retrieval"] = {"top_k": k, "rerank": False, "rerank_candidate_k": 20, "rerank_top_k": 10, "ircot": False, "max_steps": 2}
    return Settings.model_validate(data)


def record_indices(half: str, subset: str) -> list[int]:
    ids = NEW500 if half == "new500" else EARLIER500
    if subset == "all":
        return ids
    return [i for i in ids if load_multihop_rag_record(i).question_type in INFNULL]


def out_dir(half: str, method: str, k: int, rep: int) -> Path:
    return RUN / half / method / f"k{k}" / f"r{rep}"


def reset_seconds(text: str) -> int | None:
    low = text.lower()
    if "429" not in low and "rate_limit" not in low and "cooldown" not in low and "usage_limit" not in low:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    return (int(match.group(1)) + 10) if match else 60


def call_with_cooldown(fn, status):
    failures = []
    for attempt in range(12):
        started = time.perf_counter()
        try:
            return fn(), failures
        except Exception as exc:
            text = repr(exc)[:700]
            wait = reset_seconds(text)
            if wait is not None:
                status(f"Relay cooldown {wait}s")
                time.sleep(wait)
                continue
            failures.append(FailedAttempt(error=text, seconds=time.perf_counter() - started))
            if attempt >= 1:
                raise
    raise RuntimeError("retrieval retry loop ended")


def template(method: str) -> SavedRetrieval:
    return ladder.final500_rows(DATASET, method)[0]


def index_dir(method: str, template_row: SavedRetrieval) -> Path:
    if method == "hipporag":
        original = ladder.loc(template_row.index_dir)
        clone = ROOT / "runs/budget_ladder/indexes/multihop_rag-hipporag" / original.name
        if (clone / "index.complete").exists():
            return clone
    return ladder.loc(template_row.index_dir)


def read_done(path: Path, prefix: str) -> set[str]:
    done = set()
    for source in sorted(path.parent.parent.glob(f"{prefix}-*/retrieval.jsonl")):
        if not source.exists():
            continue
        for line in source.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if not row.get("retrieval_error"):
                    done.add(row["record_id"])
    return done


def retrieve_one(record, args, pipeline, template_row, run_settings, documents, pages, corpus_key, status):
    started_at = datetime.now(UTC)
    with measure(run_settings.pricing) as cost:
        def once():
            search = lambda question: benchmark.search_method(
                record.question if question is None else question,
                method=args.method,
                pipeline=pipeline,
                documents=documents,
                pages=pages,
                corpus_key=corpus_key,
                indexed_corpora=set(),
                index_dir=index_dir(args.method, template_row),
                top_k=args.k,
            )
            retrieval = search(None)
            steps = benchmark.refine_retrieval(record.question, retrieval, search, pipeline.llm, run_settings.retrieval, None)
            return retrieval, steps
        (retrieval, steps), failures = call_with_cooldown(once, status)
    return SavedRetrieval(
        method=args.method,
        dataset=DATASET,
        record_id=record.id,
        question_type=record.question_type,
        question=record.question,
        canonical_answer=record.answer,
        expected_answers=list(record.answer_aliases()),
        supporting_sentences=list(record.supporting_sentences()),
        retrieval=retrieval,
        index_dir=index_dir(args.method, template_row),
        storage_mb=template_row.storage_mb,
        llm_usage=[benchmark.Usage(prompt_tokens=c.input_tokens, completion_tokens=c.output_tokens, total_tokens=c.input_tokens + c.output_tokens) for c in cost.calls if c.kind == "responses"],
        question_cost=cost,
        reasoning_steps=steps,
        options=template_row.options.model_copy(update={"top_k": args.k}),
        complexity=getattr(record, "complexity", None),
        corpus_sha256=template_row.corpus_sha256,
        retrieval_error=None,
        failed_attempts=failures,
        started_at=started_at,
        concurrency=args.workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--half", choices=["new500", "earlier500"], required=True)
    parser.add_argument("--method", choices=["rag", "graphrag", "raptor", "hipporag"], required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--repeat", type=int, choices=[2, 3], required=True)
    parser.add_argument("--subset", choices=["all", "infnull"], default="all")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=True)
    ladder.relay_env()
    os.environ["RECRAG_RAPTOR_TOKEN_CAP"] = "0"
    run_settings = settings(args.k)
    template_row = template(args.method)
    records = [load_multihop_rag_record(i) for i in record_indices(args.half, args.subset)]
    records = records[args.shard::args.shards]
    if args.limit:
        records = records[:args.limit]
    target = out_dir(args.half, args.method, args.k, args.repeat)
    shard_dir = RUN / "work" / f"{args.half}-{args.method}-k{args.k}-r{args.repeat}-{args.subset}" / f"{shard_prefix(args.method, args.k)}-{args.shard}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    retrieval_path = shard_dir / "retrieval.jsonl"
    done = read_done(retrieval_path, shard_prefix(args.method, args.k))
    records = [r for r in records if r.id not in done]
    (shard_dir / "settings.json").write_text(run_settings.model_dump_json(indent=2))
    state = {"message": "starting"}

    def status(message: str) -> None:
        state["message"] = message
        (shard_dir / "status.json").write_text(json.dumps({"stage": "running", "progress": f"{len(done)}/{len(records) + len(done)}", "message": message, "updated": datetime.now(UTC).isoformat()}, indent=1))

    if not records:
        status("complete")
        return
    first = records[0]
    documents = benchmark.split_pages(first.pages)
    corpus_key = template_row.corpus_sha256 or sha256("\n\n".join(documents).encode()).hexdigest()
    idx = index_dir(args.method, template_row)
    if args.method == "hipporag":
        ladder.patch_hipporag_memory()
    with metering_builds(run_settings.pricing), method_setup(args.method)(run_settings, idx, DATASET) as pipeline:
        def one(record):
            row = retrieve_one(record, args, pipeline, template_row, run_settings, documents, first.pages, corpus_key, status)
            with retrieval_path.open("a") as f:
                f.write(row.model_dump_json() + "\n")
            done.add(record.id)
            if len(done) % 10 == 0:
                status(f"saved {record.id}")
            print(f"{args.method} k{args.k} r{args.repeat} {record.id}", flush=True)
        if args.method in {"rag", "raptor"} and args.workers > 1:
            one(records[0])
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(one, records[1:]))
        else:
            for record in records:
                one(record)
    status("complete")


if __name__ == "__main__":
    main()

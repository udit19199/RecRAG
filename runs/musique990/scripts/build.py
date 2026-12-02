"""Build the MuSiQue Normal RAG index or Agentic Hybrid RAG graph.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/build.py rag
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/build.py graphrag
"""

import json
import os
import sqlite3
import sys
import time
import tomllib
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

method = sys.argv[1] if len(sys.argv) > 1 else ""
if method not in {"rag", "graphrag"}:
    raise SystemExit("method must be rag or graphrag")
route = sys.argv[2] if len(sys.argv) > 2 else "flex"
if route not in {"flex", "relay"}:
    raise SystemExit("route must be flex or relay")

MUSIQUE = ROOT / "runs/musique990"
DATASET = "musique"
ROWS = MUSIQUE / "questions_rows.json"
RELAY_CONFIG = ROOT / "runs/fresh500/config.relay.toml"
EXTRACTION_CONCURRENCY = int(os.environ.get("RECRAG_EXTRACTION_CONCURRENCY", "3"))
os.environ["RECRAG_RUN_NAMESPACE"] = "musique990"
os.environ["RECRAG_MUSIQUE_ROWS"] = str(ROWS)
os.environ["RECRAG_CONFIG"] = str(RELAY_CONFIG)
if route == "flex":
    os.environ["RECRAG_BUILD_SERVICE_TIER"] = "flex"
os.environ["RECRAG_BUILD_NO_DEFAULT_FALLBACK"] = "1"
BUILD_HARD_CAP_USD = 4.40 if route == "flex" else 15.0
PRIOR_BUILD_COST_USD = float(os.environ.get("RECRAG_BUILD_PRIOR_COST_USD", "0"))
if PRIOR_BUILD_COST_USD >= BUILD_HARD_CAP_USD:
    raise SystemExit(f"prior build cost ${PRIOR_BUILD_COST_USD:.4f} reaches the cap")
os.environ["RECRAG_BUILD_COST_CAP_USD"] = str(BUILD_HARD_CAP_USD - PRIOR_BUILD_COST_USD)

from dotenv import load_dotenv

import benchmark
from cost import metering_builds, unmetered
from dataset import load_musique_corpus

load_dotenv(ROOT / ".env", override=True)
settings = benchmark.Settings.model_validate(
    tomllib.loads(RELAY_CONFIG.read_text(encoding="utf-8"))
)
pages = load_musique_corpus()
documents = benchmark.split_pages(pages)
corpus_key = sha256("\n\n".join(documents).encode()).hexdigest()

import tiktoken

tokenizer = tiktoken.get_encoding("cl100k_base")
tokens = sum(len(tokenizer.encode(document)) for document in documents)
embedding_estimate = tokens * settings.pricing.embedding_per_million / 1_000_000
print(
    "corpus pages",
    len(pages),
    "chunks",
    len(documents),
    "tokens",
    tokens,
    "estimated embedding cost USD",
    round(embedding_estimate, 4),
    flush=True,
)
if embedding_estimate > 1:
    raise SystemExit(
        f"estimated embedding cost ${embedding_estimate:.4f} is over the $1 stop"
    )


def write_status(stage: str, progress: str, error: str = "none") -> None:
    MUSIQUE.mkdir(parents=True, exist_ok=True)
    (MUSIQUE / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )


run_root = ROOT / "runs/musique990"
index_dir = (
    run_root
    / method
    / "indexes"
    / benchmark.index_key(method, DATASET, corpus_key, settings)
)
out = run_root / method / "build"
out.mkdir(parents=True, exist_ok=True)
stats = {
    "pages": len(pages),
    "chunks": len(documents),
    "tokens": tokens,
    "embedding_estimate_usd": embedding_estimate,
    "corpus_sha256": corpus_key,
}
(out / "corpus_stats.json").write_text(json.dumps(stats, indent=1) + "\n")

if method == "graphrag":
    import graphrag_retrieval

    uncapped_rebuild = graphrag_retrieval.rebuild_graph

    def capped_rebuild(*args, **kwargs):
        kwargs["extraction_concurrency"] = min(
            kwargs["extraction_concurrency"], EXTRACTION_CONCURRENCY
        )
        kwargs["extraction_batch_size"] = 330
        return uncapped_rebuild(*args, **kwargs)

    graphrag_retrieval.rebuild_graph = capped_rebuild


def relay_env() -> None:
    import yaml

    config = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())
    key = config["access"]["api-keys"][0]
    os.environ["RECRAG_LLM_BASE_URL"] = "http://127.0.0.1:8317/v1"
    os.environ["RECRAG_LLM_API_KEY"] = key
    os.environ["RECRAG_RESPONSES_BASE_URL"] = "http://127.0.0.1:8317/v1"
    os.environ["RECRAG_RESPONSES_API_KEY"] = key
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)


started_at = datetime.now(UTC)
started = perf_counter()
errors: list[str] = []
ATTEMPTS = 20


def purge_map_properties() -> None:
    database = f"recrag-benchmark-{index_dir.name[:24]}"
    path = run_root / "graphrag" / "construction-cache" / f"{database}.sqlite"
    rows = []
    with sqlite3.connect(path) as db:
        for key, result in db.execute(
            "SELECT key, result FROM chat_generations"
        ).fetchall():
            generation = json.loads(json.loads(result)[0])
            body = generation.get("text") or (generation.get("message") or {}).get(
                "content"
            )
            try:
                graph = json.loads(str(body))
            except ValueError:
                continue
            items = (
                graph.get("nodes", []) + graph.get("relationships", [])
                if isinstance(graph, dict)
                else []
            )
            if any(
                isinstance(p.get("value"), dict)
                for x in items
                for p in x.get("properties", [])
            ):
                rows.append({"key": key, "reply": str(body)[:600]})
                db.execute("DELETE FROM chat_generations WHERE key = ?", [key])
        db.commit()
    (
        out / f"purged_construction_rows.{datetime.now(UTC):%Y%m%dT%H%M%S}.json"
    ).write_text(json.dumps(rows, indent=1))


if route == "relay":
    relay_env()
write_status("running", f"building {method} on {route}", "none")
with metering_builds(settings.pricing) as build_cost:
    for attempt in range(ATTEMPTS):
        try:
            with (
                benchmark.method_setup(method)(
                    settings, index_dir, DATASET
                ) as pipeline,
                unmetered(),
            ):
                benchmark.search_method(
                    benchmark.WARMUP_QUESTION,
                    method=method,
                    pipeline=pipeline,
                    documents=documents,
                    pages=pages,
                    corpus_key=corpus_key,
                    indexed_corpora=set(),
                    index_dir=index_dir,
                    top_k=settings.retrieval.top_k,
                )
            break
        except Exception as exc:
            errors.append(f"{datetime.now(UTC).isoformat()} {exc!r}"[:500])
            (out / "build_errors.log").write_text("\n".join(errors) + "\n")
            print("BUILD ATTEMPT FAILED", attempt + 1, repr(exc)[:300], flush=True)
            (out / "build_cost.partial.json").write_text(build_cost.model_dump_json())
            text = str(exc).lower()
            if (
                attempt + 1 == ATTEMPTS
                or "cost cap" in text
                or ("cooldown" in text and route == "default")
                or ("429" in text and route == "default")
                or ("rate limit" in text and route == "default")
            ):
                write_status("failed", f"building {method}", repr(exc)[:300])
                raise
            if (
                method == "graphrag"
                and "Property values can only be of primitive types" in str(exc)
            ):
                purge_map_properties()
            time.sleep(60)
seconds = perf_counter() - started
(out / "build_cost.json").write_text(
    benchmark.BuildCostReport(
        cost=build_cost,
        list_usd=build_cost.list_usd(settings.pricing),
        billed_usd=build_cost.estimated_usd,
    ).model_dump_json(indent=2)
)
(out / "build.json").write_text(
    json.dumps(
        {
            "dataset": DATASET,
            "method": method,
            "pages": len(pages),
            "chunks": len(documents),
            "tokens": tokens,
            "embedding_estimate_usd": embedding_estimate,
            "corpus_sha256": corpus_key,
            "index_dir": str(index_dir),
            "started_at": started_at.isoformat(),
            "seconds": seconds,
            "extraction_concurrency": (
                EXTRACTION_CONCURRENCY if method == "graphrag" else None
            ),
            "relay_config": str(RELAY_CONFIG),
            "route": route,
            "restarts": errors,
            "missing_usage_calls": build_cost.missing_usage_calls,
            "prior_cost_usd": PRIOR_BUILD_COST_USD,
            "billed_usd": (
                None
                if build_cost.estimated_usd is None
                else build_cost.estimated_usd + PRIOR_BUILD_COST_USD
            ),
            "process_billed_usd": build_cost.estimated_usd,
            "list_usd": build_cost.list_usd(settings.pricing),
        },
        indent=1,
    )
    + "\n"
)
write_status("done", f"built {method} in {round(seconds)}s", "none")
print("BUILT", DATASET, method, round(seconds), "s", "billed", build_cost.estimated_usd)

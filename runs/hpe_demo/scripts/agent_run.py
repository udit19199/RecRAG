"""Agentic Hybrid RAG on the HPE release-notes demo question (runs/hpe_demo/SPEC.md).

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/hpe_demo/scripts/agent_run.py estimate
  PYTHONPATH=. .venv/bin/python runs/hpe_demo/scripts/agent_run.py build
  PYTHONPATH=. .venv/bin/python runs/hpe_demo/scripts/agent_run.py run [REPEATS]

Same agent as the research runs (graphrag_retrieval.py: vector_search + cypher_search,
at most 5 model steps, picks plus fill to 10) on the same 650 chunks as run.py.
Model calls go through Relay (RECRAG_RESPONSES_BASE_URL); embeddings stay on the
OpenAI API. The graph lives in its own Neo4j database, HPE_DATABASE. Graph text,
extraction cache and schema stay in LOCAL/agent; agent_results.json holds labels only.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

DOCS = Path.home() / "Workspace/local/hpe/demo-hpe-docs"
RELAY_URL = "http://127.0.0.1:8317/v1"
RELAY_CONFIG = Path.home() / ".relay/config.yaml"
HPE_DATABASE = "hpe-demo-aoscx-8100"
DEMO = "q7"
EXTRACTION_CONCURRENCY = 2
WORK = DOCS / "agent"


def use_relay() -> None:
    import yaml

    key = yaml.safe_load(RELAY_CONFIG.read_text())["access"]["api-keys"][0]
    os.environ["RECRAG_RESPONSES_BASE_URL"] = RELAY_URL
    os.environ["RECRAG_RESPONSES_API_KEY"] = key
    os.environ["RECRAG_CACHE_ROOT"] = str(WORK / "cache")
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_AGENT_NO_GRAPH", None)


use_relay()

from openai import OpenAI  # noqa: E402

from benchmark import split_pages  # noqa: E402
from cost import MeteredClient, indexing, measure, metering_builds  # noqa: E402
from dataset import SourcePage  # noqa: E402
from graphrag_construction import (  # noqa: E402
    EXTRACTION_INSTRUCTION,
    ONTOLOGY_EXTRACTION_PROMPT,
    ExtractedGraph,
)
from graphrag_retrieval import (  # noqa: E402
    EVIDENCE_ID,
    RETRIEVAL_TOP_K,
    GraphRAG,
    answer_text,
    evidence_id,
    graph_schema,
    parse_vector_evidence,
)
from rag_retrieval import ResponsesLLM  # noqa: E402
from runs.hpe_demo.scripts.common import (  # noqa: E402
    HERE, TITLE, ask, gold_ranks, is_right, load_questions, load_settings, norm,
)

RESULTS = HERE / "agent_results.json"
LABEL = re.compile(r"version (\S+?): (.+?)$")
LINE = re.compile(r"^\[(E[0-9a-f]{6})\] (.*)$", re.M)
CYPHER = re.compile(r"^Cypher query: (.*?)\nRows returned", re.S)


def load_pages() -> list[SourcePage]:
    pages = []
    for path in sorted((DOCS / "docs").glob("*.txt")):
        title, body = path.read_text().split("\n", 1)
        pages.append(SourcePage(title=title, passages=[body]))
    return pages


def make_rag() -> GraphRAG:
    WORK.mkdir(parents=True, exist_ok=True)
    config = (Path(__file__).resolve().parents[3] / "config.toml").read_text()
    config = re.sub(r"(?m)^extraction_concurrency = \d+", f"extraction_concurrency = {EXTRACTION_CONCURRENCY}", config)
    config = re.sub(r"(?ms)(\[llm\].*?^timeout = )\d+", r"\g<1>600", config, count=1)
    local = WORK / "config.toml"
    local.write_text(config)
    return GraphRAG.from_config(local, dataset="hpe_release_notes")


def answer_llm(settings) -> tuple[OpenAI, ResponsesLLM]:
    client = OpenAI(
        base_url=RELAY_URL, api_key=os.environ["RECRAG_RESPONSES_API_KEY"],
        timeout=settings.llm.timeout, max_retries=0,
        http_client=MeteredClient(timeout=settings.llm.timeout),
    )
    return client, ResponsesLLM(client, settings)


def label_of(title: str | None) -> dict:
    match = LABEL.search(title or "")
    return {"version": match.group(1), "section": match.group(2)} if match else {"version": None, "section": None}


def is_gold(question, text: str) -> bool:
    return any(
        norm(text).startswith(norm(TITLE + g.doc)) and norm(g.phrase) in norm(text)
        for g in question.gold
    )


def read_search(step: dict, question) -> dict:
    """One tool call from the agent's trace, reduced to labels (no passage text)."""
    results = []
    for tag, content in LINE.findall(step["output"]):
        evidence = parse_vector_evidence(content)
        results.append({
            "tag": tag,
            "kind": "passage" if evidence else "graph row",
            "gold": bool(evidence) and is_gold(question, evidence.text),
            **(label_of(evidence.title) if evidence else {}),
        })
    search = {
        "tool": step["tool"],
        "query": step["args"].get("query_text"),
        "status": step["status"],
        "results": results,
    }
    cypher = CYPHER.match(step["output"])
    if cypher:
        search["cypher"] = cypher.group(1)
    return search


def agent_once(rag: GraphRAG, llm: ResponsesLLM, question, schema: str, settings) -> dict:
    """One full run: the agent searches and picks 10, the answer model answers."""
    retriever = rag.retriever(HPE_DATABASE, neo4j_schema=schema)
    started = time.perf_counter()
    with measure(settings.pricing) as cost:
        found = retriever.search(question.question, top_k=RETRIEVAL_TOP_K)
        usage_start = len(llm.usage)
        passages = [answer_text(str(item.content)) for item in found.items]
        reply = ask(llm, passages, question.question)
    trace = (found.metadata or {}).get("trace", [])
    searches = [read_search(step, question) for step in trace if step["tool"] != "select_evidence"]
    for number, search in enumerate(searches, 1):
        search["n"] = number
    by_tag: dict[str, list[dict]] = {}
    for search in searches:
        for result in search["results"]:
            by_tag.setdefault(result["tag"], []).append(result)
    sent_tags = [evidence_id(str(item.content)) for item in found.items]
    pick_step = next((s for s in trace if s["tool"] == "select_evidence"), {"output": ""})
    picked = list(dict.fromkeys(tag for tag in EVIDENCE_ID.findall(pick_step["output"]) if tag in sent_tags))
    sent = []
    for rank, (item, tag) in enumerate(zip(found.items, sent_tags), 1):
        content = str(item.content)
        evidence = parse_vector_evidence(content)
        text = answer_text(content)
        sent.append({
            "rank": rank, "tag": tag, "picked_by_agent": tag in picked,
            "kind": "passage" if evidence else "graph row",
            "gold": bool(evidence) and is_gold(question, evidence.text),
            **(label_of(evidence.title) if evidence else {}),
            "gold": bool(evidence) and is_gold(question, text),
        })
        for result in by_tag.get(tag, []):
            result["gold"] = result["gold"] or sent[-1]["gold"]
    ranks = gold_ranks(question, passages)
    gold = [
        {"doc": g.doc, "sent": r is not None, "rank_in_sent": r}
        for g, r in zip(question.gold, ranks)
    ]
    right = is_right(question, reply)
    outcome = "right" if right else "couldnt_answer" if "insufficient information" in norm(reply) else "wrong"
    responses = [c for c in cost.calls if c.kind == "responses"]
    agent_calls = responses[:-1]
    return {
        "question": question.id,
        "searches": searches,
        "picked_tags": picked,
        "picks_used": pick_step.get("results", 0),
        "sent": sent,
        "gold": gold,
        "answer": reply,
        "right": right,
        "outcome": outcome,
        "tokens": {
            "agent_and_cypher_calls": len(agent_calls),
            "model_input": sum(c.input_tokens for c in agent_calls),
            "model_output": sum(c.output_tokens for c in agent_calls),
            "answer_input": sum(u.prompt_tokens for u in llm.usage[usage_start:]),
            "answer_output": sum(u.completion_tokens for u in llm.usage[usage_start:]),
        },
        "seconds": round(time.perf_counter() - started, 1),
    }


def extraction_prompt_tokens(chunks: list[str], rag: GraphRAG) -> dict:
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    schema = rag._ontology.model_dump(exclude_none=True)
    fixed = encoding.encode(ONTOLOGY_EXTRACTION_PROMPT.format(text="", schema=schema, examples=""))
    fixed += encoding.encode(EXTRACTION_INSTRUCTION)
    fixed += encoding.encode(json.dumps(ExtractedGraph.model_json_schema()))
    chunk_tokens = [len(encoding.encode(c)) for c in chunks]
    return {"chunks": len(chunks), "fixed_per_call": len(fixed), "chunk_total": sum(chunk_tokens),
            "input_total": len(fixed) * len(chunks) + sum(chunk_tokens)}


def build() -> None:
    settings = load_settings()
    pages = load_pages()
    rag = make_rag()
    try:
        with metering_builds(settings.pricing) as cost, indexing():
            started = time.perf_counter()
            rag.construct(pages, database=HPE_DATABASE)
        schema = graph_schema(rag._driver, HPE_DATABASE, rag._config.graphrag.timeout)
        (WORK / "graph.schema").write_text(schema)
        counts = rag._driver.execute_query(
            "MATCH (n) WITH count(n) AS nodes OPTIONAL MATCH ()-[r]->() "
            "RETURN nodes, count(r) AS relationships", database_=HPE_DATABASE,
        ).records[0].data()
        calls = [c for c in cost.calls if c.kind == "responses"]
        summary = {
            **counts, "database": HPE_DATABASE, "seconds": round(time.perf_counter() - started),
            "extraction_calls": len(calls), "input_tokens": sum(c.input_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "embedding_tokens": sum(c.input_tokens for c in cost.calls if c.kind == "embeddings"),
            "failed_calls": len(cost.failed_calls),
        }
        (WORK / "build.json").write_text(json.dumps(summary, indent=1))
        print("BUILD", summary)
    finally:
        rag.close()


def write_results(runs: list[dict], repeats: int, settings) -> None:
    build_info = json.loads((WORK / "build.json").read_text())
    question = next(q for q in load_questions() if q.id == DEMO)
    RESULTS.write_text(json.dumps({
        "question": question.id,
        "model": settings.llm.model, "reasoning_effort": settings.llm.reasoning_effort,
        "agent": "Agentic Hybrid RAG: vector_search + cypher_search, at most 5 model steps, "
                 "the agent picks up to 10 results, the rest filled by similarity",
        "documents": len(load_pages()), "graph": {k: build_info[k] for k in ("database", "nodes", "relationships")},
        "requested_repeats": repeats, "completed_runs": len(runs),
        "right": sum(r["right"] for r in runs), "runs": runs,
    }, indent=1))


def run(repeats: int) -> None:
    settings = load_settings()
    question = next(q for q in load_questions() if q.id == DEMO)
    schema = (WORK / "graph.schema").read_text()
    rag = make_rag()
    client, llm = answer_llm(settings)
    runs = []
    try:
        for number in range(1, repeats + 1):
            result = {"run": number, **agent_once(rag, llm, question, schema, settings)}
            runs.append(result)
            write_results(runs, repeats, settings)
            print(number, result["outcome"], repr(result["answer"][:80]),
                  [(s["tool"], len(s["results"])) for s in result["searches"]],
                  [g["sent"] for g in result["gold"]], result["tokens"], flush=True)
    finally:
        rag.close()
        client.close()
    print("RESULTS", RESULTS)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "estimate":
        rag = make_rag()
        try:
            chunks = split_pages(load_pages())
            print(json.dumps(extraction_prompt_tokens(chunks, rag)))
        finally:
            rag.close()
    elif command == "build":
        build()
    elif command == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        sys.exit(__doc__)

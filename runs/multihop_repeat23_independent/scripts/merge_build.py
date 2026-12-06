from __future__ import annotations

import json, sys, tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))

import benchmark
import ladder
from common import RUN, cell, questions, retrieval_jobs, shard_prefix, work
from cost import QuestionCost
from dataset import load_multihop_rag_record

INFNULL = {"inference_query", "null_query"}


def high_settings(k: int) -> str:
    benchmark.LLMSettings.model_fields["reasoning_effort"].annotation = str
    benchmark.LLMSettings.model_rebuild(force=True)
    benchmark.Settings.model_rebuild(force=True)
    data = tomllib.loads((ROOT / "runs/fresh500/config.relay.toml").read_text())
    data["llm"]["reasoning_effort"] = "medium"
    data["retrieval"] = {"top_k": k, "rerank": False, "rerank_candidate_k": 20, "rerank_top_k": 10, "ircot": False, "max_steps": 2}
    return benchmark.Settings.model_validate(data).model_dump_json(indent=2)


def expected_ids(half: str, subset: str) -> list[str]:
    new, old = questions()
    ids = new if half == "new500" else old
    if subset == "all":
        return [f"multihop-rag-{i}" for i in ids]
    return [f"multihop-rag-{i}" for i in ids if load_multihop_rag_record(i).question_type in INFNULL]


def merge_job(job: dict) -> Path:
    folder = work(job["half"], job["method"], job["k"], job["rep"], job["subset"])
    rows = {}
    for shard in sorted(folder.glob(f"{shard_prefix(job['method'], job['k'])}-*/retrieval.jsonl")):
        for line in shard.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["record_id"]] = row
    expected = expected_ids(job["half"], job["subset"])
    missing = [x for x in expected if x not in rows]
    if missing:
        raise RuntimeError(f"{folder}: missing {len(missing)} rows")
    bad = [x for x in expected if rows[x].get("retrieval_error")]
    if bad:
        raise RuntimeError(f"{folder}: {len(bad)} retrieval errors")
    out = cell(job["half"], job["method"], job["k"], job["rep"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(high_settings(job["k"]))
    (out / "retrieval.jsonl").write_text("".join(json.dumps(rows[x], separators=(",", ":")) + "\n" for x in expected))
    return out


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fill_row(agent, normal, k: int):
    passages = list(agent["retrieval"]["passages"])
    scores = [0.0] * len(passages)
    seen = set(passages)
    for passage, score in zip(normal["retrieval"]["passages"], normal["retrieval"]["scores"]):
        if len(passages) >= k:
            break
        if passage not in seen:
            passages.append(passage)
            scores.append(score)
            seen.add(passage)
    row = dict(agent)
    row["retrieval"] = dict(agent["retrieval"])
    row["retrieval"]["passages"] = passages
    row["retrieval"]["scores"] = scores
    row["retrieval"]["evidence"] = []
    row["retrieval"]["trace"] = [{"tool": f"agent_independent_then_top{k}_fill"}]
    row["options"] = dict(row["options"])
    row["options"]["top_k"] = k
    row["question_cost"] = {"calls": [], "missing_usage_calls": 0, "failed_calls": []}
    row["llm_usage"] = []
    return row


def final500_rows(rep: int) -> dict[str, dict]:
    registry = json.loads((ROOT / "runs/final500/run_registry.json").read_text())
    rows = {}
    for part in registry["multihop_rag"]["graphrag"][str(rep)]:
        path = ladder.loc(part) / "retrieval.jsonl"
        for row in read_rows(path):
            rows[row["record_id"]] = row
    return rows


def build_graph100() -> None:
    for rep in [2, 3]:
        agents = {r["record_id"]: r for r in read_rows(cell("new500", "graphrag", 10, rep) / "retrieval.jsonl")}
        normal = {r["record_id"]: r for r in read_rows(cell("new500", "rag", 100, rep) / "retrieval.jsonl")}
        out = cell("new500", "graphrag", 100, rep)
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(high_settings(100))
        ids = sorted(agents)
        (out / "retrieval.jsonl").write_text("".join(json.dumps(fill_row(agents[x], normal[x], 100), separators=(",", ":")) + "\n" for x in ids))

        old_agents = final500_rows(rep)
        old_normal = {r["record_id"]: r for r in read_rows(cell("earlier500", "rag", 100, rep) / "retrieval.jsonl")}
        out = cell("earlier500", "graphrag", 100, rep)
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(high_settings(100))
        ids = sorted(old_normal)
        (out / "retrieval.jsonl").write_text("".join(json.dumps(fill_row(old_agents[x], old_normal[x], 100), separators=(",", ":")) + "\n" for x in ids))


def main() -> None:
    only = sys.argv[1:]
    written = []
    for job in retrieval_jobs():
        if only and f"{job['method']}/k{job['k']}" not in only:
            continue
        written.append(str(merge_job(job).relative_to(ROOT)))
    if not only:
        build_graph100()
    print(json.dumps({"merged": len(written), "cells": written}, indent=1))


if __name__ == "__main__":
    main()

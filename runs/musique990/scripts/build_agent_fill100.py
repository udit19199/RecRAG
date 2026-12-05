"""Build the MuSiQue agent-picks-plus-Normal-RAG-fill k100 retrieval cell."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import benchmark  # noqa: E402

MUSIQUE = ROOT / "runs/musique990"
OUT = MUSIQUE / "cells/graphrag/agent_fill100"


def rows(path: Path) -> list[benchmark.SavedRetrieval]:
    return [benchmark.SavedRetrieval.model_validate_json(line) for line in path.open() if line.strip()]


def main() -> None:
    agents = rows(MUSIQUE / "cells/graphrag/agent/retrieval.jsonl")
    normal = {row.record_id: row for row in rows(MUSIQUE / "cells/rag/k100/retrieval.jsonl")}
    if len(agents) != 990 or len(normal) != 990:
        raise SystemExit("agent and Normal RAG k100 inputs must both have 990 rows")
    built = []
    for agent in agents:
        pool = normal[agent.record_id]
        passages = list(agent.retrieval.passages)
        scores = [0.0] * len(passages)
        seen = set(passages)
        for passage, score in zip(pool.retrieval.passages, pool.retrieval.scores, strict=True):
            if len(passages) == 100:
                break
            if passage not in seen:
                passages.append(passage)
                scores.append(score)
                seen.add(passage)
        passages = passages[:100]
        scores = scores[:100]
        built.append(agent.model_copy(update={
            "retrieval": agent.retrieval.model_copy(update={
                "passages": passages,
                "scores": scores,
                "evidence": [],
                "trace": [{"tool": "agent_then_rag_k100_fill"}],
            }),
            "question_cost": benchmark.QuestionCost(),
            "llm_usage": [],
            "options": agent.options.model_copy(update={"top_k": 100}),
        }))
    OUT.mkdir(parents=True, exist_ok=True)
    settings = json.loads((MUSIQUE / "cells/graphrag/agent/settings.json").read_text())
    settings["retrieval"]["top_k"] = 100
    (OUT / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    text = "".join(row.model_dump_json() + "\n" for row in built)
    path = OUT / "retrieval.jsonl"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists with different content; refusing to overwrite")
    path.write_text(text)
    print(f"built {len(built)} rows at {path}; min items {min(len(r.retrieval.passages) for r in built)}")


if __name__ == "__main__":
    main()

"""Normal RAG with 10 and 100 passages on HPE release notes (runs/hpe_demo/SPEC.md).

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/hpe_demo/scripts/run.py DOCS_DIR WORK_DIR

DOCS_DIR holds one text file per release-note page (first line is the title).
WORK_DIR gets the index and the full retrieved passages; both stay off the public
repo because they are HPE document text. Answers and checks go to
runs/hpe_demo/results.json.
"""

import json
import sys
from pathlib import Path

import rag_retrieval
from benchmark import NEWS_QA_INSTRUCTION, split_pages
from dataset import SourcePage
from runs.hpe_demo.scripts.common import HERE, ask, gold_ranks, is_right, load_questions, load_settings

DOCS, WORK = Path(sys.argv[1]), Path(sys.argv[2])
KS = (10, 100)
REPEATS = 3

settings = load_settings()
questions = load_questions()

pages = []
for path in sorted(DOCS.glob("*.txt")):
    title, body = path.read_text().split("\n", 1)
    pages.append(SourcePage(title=title, passages=[body]))
chunks = split_pages(pages)
print(f"{len(pages)} documents, {len(chunks)} chunks")

index_dir = WORK / "index"
results = []
saved_passages = {}
with rag_retrieval.setup(settings, index_dir, "hpe_release_notes") as tools:
    for q in questions:
        hits = rag_retrieval.retrieve(
            documents=chunks, question=q.question, index_dir=index_dir,
            embeddings=tools.embeddings, top_k=max(KS),
        )
        saved_passages[q.id] = hits.passages
        ranks = gold_ranks(q, hits.passages)
        for k in KS:
            answers = []
            for _ in range(REPEATS):
                reply = ask(tools.llm, hits.passages[:k], q.question)
                answers.append({"answer": reply, "right": is_right(q, reply)})
            row = {
                "id": q.id, "passages": k,
                "gold_rank_in_top100": ranks,
                "both_gold_in_context": all(r is not None and r <= k for r in ranks),
                "answers": answers,
                "right": sum(a["right"] for a in answers),
            }
            results.append(row)
            print(q.id, k, ranks, row["right"], "/", REPEATS, [a["answer"][:60] for a in answers], flush=True)

usage = tools.llm.usage
(WORK / "passages.json").write_text(json.dumps(saved_passages, indent=1))
(HERE / "results.json").write_text(json.dumps({
    "model": settings.llm.model, "reasoning_effort": settings.llm.reasoning_effort,
    "embedding": settings.embedding.model, "documents": len(pages), "chunks": len(chunks),
    "answer_prompt": NEWS_QA_INSTRUCTION, "repeats": REPEATS,
    "answer_tokens": {"input": sum(u.prompt_tokens for u in usage), "output": sum(u.completion_tokens for u in usage)},
    "results": results,
}, indent=1))
print("RESULTS", HERE / "results.json")

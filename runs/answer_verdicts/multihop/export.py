"""Judge every answered MultiHop-RAG question, for both answer models.

One verdict per distinct (question, answer) pair; the same pair is the same task
for the judge whatever cell, k, repeat or model produced it.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/multihop_answer_judge/export.py
"""

from __future__ import annotations

import glob
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.subagent_judge import AnswerItem, JudgeItems, _Result, answer_key  # noqa: E402

OUT = ROOT / "runs/answer_verdicts/multihop"
VERDICT_SOURCES = [
    ROOT / "runs/final500/judge/answers",
    ROOT / "runs/budget_ladder/judge/answers",
    ROOT / "runs/nograph/judge/answers",
    ROOT / "runs/fresh500/judge/answers",
    ROOT / "runs/qwen/judge/answers",
    ROOT / "runs/qwen/judge_fair/answers",
    OUT / "answers",
]


def verdicts() -> set[str]:
    ids: set[str] = set()
    for source in VERDICT_SOURCES:
        if not source.exists():
            continue
        for path in sorted(source.glob("verdicts-answers-*.json")):
            try:
                rows = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            ids.update(row["id"] for row in rows)
    return ids


def cells() -> list[str]:
    registry = json.loads((ROOT / "runs/final500/run_registry.json").read_text())["multihop_rag"]
    dirs: list[str] = []
    for method in ("rag", "raptor", "hipporag", "graphrag"):
        dirs += [str(Path(d)) for rep in ("1", "2", "3") for d in registry[method][rep]]
        dirs += glob.glob(str(ROOT / f"runs/budget_ladder/cells/multihop_rag/{method}/k*"))
        dirs += glob.glob(str(ROOT / f"runs/fresh500/cells/multihop_rag/{method}/k*"))
    dirs += glob.glob(str(ROOT / "runs/fresh500/cells/multihop_rag/graphrag_nograph/*"))
    dirs += [
        d for d in glob.glob(str(ROOT / "runs/qwen/cells/multihop_rag/*/"))
        if os.path.basename(d.rstrip("/")).startswith(("earlier_", "fresh_"))
    ]
    return dirs


def main() -> None:
    folder = OUT / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    known = verdicts()
    items, seen = [], set()
    rows = 0
    for cell in cells():
        path = Path(cell) / "results.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            result = _Result.model_validate(json.loads(line))
            rows += 1
            key = answer_key(result.question, result.answer)
            if key in known or key in seen or not result.answer.strip():
                continue
            seen.add(key)
            items.append(
                {
                    "id": key,
                    "kind": "answer",
                    "question": result.question,
                    "gold_answers": result.expected_answers or ["Insufficient information."],
                    "model_answer": result.answer,
                }
            )
    random.Random(20261113).shuffle(items)
    first = 1 + max(
        (int(p.stem.rsplit("-", 1)[1]) for p in folder.glob("items-answers-*.json")),
        default=-1,
    )
    for number, start in enumerate(range(0, len(items), 60), start=first):
        chunk = [AnswerItem.model_validate(item) for item in items[start : start + 60]]
        (folder / f"items-answers-{number:03d}.json").write_text(
            JudgeItems(answers=chunk, evidence=[]).model_dump_json(indent=1)
        )
    print(json.dumps({"rows": rows, "pairs_queued": len(items), "first_file": first}, indent=1))


if __name__ == "__main__":
    main()

"""Export and score Haiku answer verdicts for the 20 Qwen cells.

Same judge, guide, item shape and reuse rules as fresh500: exact matches and
abstentions are not judged, a question+answer pair judged before is reused.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/qwen/scripts/judge_qwen.py export
  PYTHONPATH=. .venv/bin/python runs/qwen/scripts/judge_qwen.py score
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.subagent_judge import (  # noqa: E402
    AnswerItem,
    JudgeItems,
    _Result,
    answer_key,
    needs_answer_judge,
)

RUN = ROOT / "runs/qwen"
CELLS = RUN / "cells/multihop_rag"
OUT = RUN / "judge"
SOURCES = [
    ROOT / "runs/final500/judge/answers",
    ROOT / "runs/budget_ladder/judge/answers",
    ROOT / "runs/nograph/judge/answers",
    ROOT / "runs/fresh500/judge/answers",
    OUT / "answers",
    OUT / "answers_fair",
    ROOT / "runs/answer_verdicts/paper_backfill/answers",
    ROOT / "runs/answer_verdicts/no_answer_gold/answers",
]


def cells() -> list[Path]:
    return sorted(
        path for path in CELLS.iterdir()
        if path.is_dir() and path.name.startswith(("earlier_", "fresh_"))
    )


def load_verdicts() -> dict[str, bool]:
    """Every Haiku answer verdict in the repo; the no-answer guide overlay wins."""
    verdicts: dict[str, bool] = {}
    for path in sorted(ROOT.glob("runs/**/verdicts-answers-*.json")):
        if "no_answer_gold" in str(path):
            continue
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for row in rows:
            if type(row.get("correct")) is bool:
                verdicts.setdefault(row["id"], row["correct"])
    for path in sorted((ROOT / "runs/answer_verdicts/no_answer_gold/answers").glob("verdicts-answers-*.json")):
        for row in json.loads(path.read_text()):
            if type(row.get("correct")) is bool:
                verdicts[row["id"]] = row["correct"]
    return verdicts


def exported() -> set[str]:
    folder = OUT / "answers"
    if not folder.exists():
        return set()
    return {
        item["id"]
        for path in folder.glob("items-answers-*.json")
        for item in json.loads(path.read_text())["answers"]
    }


def export(fresh: bool = False, folder_name: str = "answers") -> None:
    folder = OUT / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    verdicts, already = ({} if fresh else load_verdicts()), (set() if fresh else exported())
    items, seen = [], set()
    for cell in cells():
        for line in (cell / "results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            result = _Result.model_validate_json(line)
            key = answer_key(result.question, result.answer)
            if not needs_answer_judge(result) or key in verdicts or key in already or key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "id": key,
                    "kind": "answer",
                    "question": result.question,
                    "gold_answers": result.expected_answers,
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
    print(json.dumps({"answer_items_exported": len(items), "first_file": first if items else None,
                      "reused_verdicts": len(verdicts)}, indent=1))


def score() -> None:
    verdicts = load_verdicts()
    report = {}
    for cell in cells():
        rows = [
            json.loads(line)
            for line in (cell / "results.jsonl").read_text().splitlines()
            if line.strip()
        ]
        per_type: dict[str, list[bool]] = {}
        unjudged = 0
        for raw in rows:
            row = _Result.model_validate(raw)
            if not row.answer.strip():
                correct = False
            else:
                key = answer_key(row.question, row.answer)
                if key not in verdicts:
                    unjudged += 1
                    continue
                correct = verdicts[key]
            per_type.setdefault(raw.get("question_type", "all"), []).append(correct)
        report[cell.name] = {
            "answered_right": {
                kind: round(100 * sum(values) / len(values), 1)
                for kind, values in per_type.items()
            },
            "judged": sum(len(v) for v in per_type.values()),
            "unjudged": unjudged,
            "rows": len(rows),
        }
    (OUT / "scored.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "export":
        export("--fresh" in sys.argv, "answers_fair" if "--fresh" in sys.argv else "answers")
    elif command == "score":
        score()
    else:
        raise SystemExit("give export or score")

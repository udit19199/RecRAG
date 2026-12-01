"""Export answer-judge items for budget-ladder cells.

Only rows where exact match failed and the model still gave an answer
(evals.subagent_judge.needs_answer_judge). A (question, answer) pair is
judged once across every cell passed, so running this on all 60 cells
costs much less than 60 separate exports.

Usage:
    PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/judge_export.py \
        runs/budget_ladder/judge/answers runs/budget_ladder/cells/*/*/k100
"""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.subagent_judge import (AnswerItem, JudgeItems, _Result,  # noqa: E402
                                  answer_key, needs_answer_judge)


def main() -> None:
    args = sys.argv[1:]
    batch = 100
    if args and args[0] == "--batch":
        batch, args = int(args[1]), args[2:]
    out_dir, run_dirs = Path(args[0]), [Path(p) for p in args[1:]]
    items: list[AnswerItem] = []
    seen: set[str] = set()
    reuse = os.environ.get("RECRAG_JUDGE_REUSE_DIR")
    if reuse:
        for path in Path(reuse).glob("verdicts-answers-*.json"):
            for verdict in json.loads(path.read_text()):
                if type(verdict["correct"]) is not bool:
                    raise ValueError(f"Invalid verdict in {path}")
                seen.add(verdict["id"])
    per_cell: dict[str, int] = {}
    for run_dir in run_dirs:
        path = run_dir / "results.jsonl"
        if not path.exists():
            continue
        count = 0
        for line in path.read_text().splitlines():
            result = _Result.model_validate_json(line)
            key = answer_key(result.question, result.answer)
            if needs_answer_judge(result) and key not in seen:
                seen.add(key)
                count += 1
                items.append(AnswerItem(
                    id=key, question=result.question,
                    gold_answers=result.expected_answers,
                    model_answer=result.answer))
        per_cell[str(run_dir)] = count
    out_dir.mkdir(parents=True, exist_ok=True)
    for number, start in enumerate(range(0, len(items), batch)):
        (out_dir / f"items-answers-{number:03d}.json").write_text(
            JudgeItems(answers=items[start:start + batch], evidence=[]
                       ).model_dump_json(indent=1))
    print(json.dumps({"items": len(items), "batches": -(-len(items) // batch),
                      "per_cell": per_cell}, indent=1))


if __name__ == "__main__":
    main()

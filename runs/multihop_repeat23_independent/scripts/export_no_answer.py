"""Export repeat answers to null questions that lack a no_answer_gold verdict.

Writes the next items-answers-NNN.json in runs/answer_verdicts/no_answer_gold/answers with
that store's guide. Judge it with:
  RECRAG_JUDGE_DIR=runs/answer_verdicts/no_answer_gold \
  RECRAG_JUDGE_STATUS=runs/answer_verdicts/no_answer_gold/status/judge.md \
  .venv/bin/python runs/fresh500/scripts/haiku_claude_runner.py answers --workers 1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))

from common import answer_cells  # noqa: E402
from evals.subagent_judge import answer_key  # noqa: E402

STORE = ROOT / "runs/answer_verdicts/no_answer_gold/answers"


def main() -> None:
    judged = {row["id"] for path in STORE.glob("verdicts-answers-*.json") for row in json.loads(path.read_text())}
    queued = {item["id"] for path in STORE.glob("items-answers-*.json") for item in json.loads(path.read_text())["answers"]}
    guide = json.loads((STORE / "items-answers-000.json").read_text())["guide"]
    items = {}
    for cell in answer_cells():
        for line in (cell / "results.jsonl").open():
            row = json.loads(line)
            if [g.strip() for g in row["expected_answers"]] != ["Insufficient information."]:
                continue
            key = answer_key(row["question"], row["answer"])
            if key in judged or key in queued or key in items:
                continue
            items[key] = {"id": key, "kind": "answer", "question": row["question"],
                          "gold_answers": row["expected_answers"], "model_answer": row["answer"]}
    if not items:
        print("nothing to export")
        return
    number = 1 + max(int(p.stem.rsplit("-", 1)[1]) for p in STORE.glob("items-answers-*.json"))
    path = STORE / f"items-answers-{number:03d}.json"
    path.write_text(json.dumps({"guide": guide, "answers": list(items.values()), "evidence": []}, indent=1, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(ROOT)}: {len(items)} items")


if __name__ == "__main__":
    main()

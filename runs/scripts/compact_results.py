"""Write compact, shareable copies of saved answer files.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/scripts/compact_results.py CELL [CELL ...]

Each cell gets results_compact.csv with the question, the gold answers, the answer
given and its scores. The prompt, retrieved text, timings and costs are left out.
answered_right follows runs/paper_numbers/build.py: a question whose only gold answer is
"No answer" or "Insufficient information." takes its verdict from
runs/answer_verdicts/no_answer_gold only; every other row takes the first verdict in
GENERAL_SOURCES order. A row with no output is 0; a row without a verdict is blank.
Also writes runs/musique990/results_by_hop.csv for every cell passed in.
"""

from __future__ import annotations

from evals.subagent_judge import answer_key

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
HOP_ORDER = ["2hop", "3hop", "4hop"]
FIELDS = ["record_id", "question_type", "question", "expected_answers", "answer",
          "answered_right"]


def rows(path: Path):
    with (path / "results.jsonl").open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


GENERAL_SOURCES = [
    "runs/final500/judge/answers",
    "runs/budget_ladder/judge/answers",
    "runs/nograph/judge/answers",
    "runs/fresh500/judge/answers",
    "runs/judge_paper/answers",
    "runs/answer_verdicts/multihop/answers",
    "runs/answer_verdicts/other/answers",
    "runs/answer_verdicts/paper_backfill/answers",
    "runs/qwen/judge/answers",
    "runs/qwen/judge_fair/answers",
]
NO_ANSWER_SOURCE = "runs/answer_verdicts/no_answer_gold/answers"


def load(sources: list[str]) -> dict[str, bool]:
    found: dict[str, bool] = {}
    for source in sources:
        for path in sorted((ROOT / source).glob("verdicts-answers-*.json")):
            for row in json.loads(path.read_text()):
                if type(row.get("correct")) is bool:
                    found.setdefault(row["id"], row["correct"])
    return found


def verdicts() -> tuple[dict[str, bool], dict[str, bool]]:
    return load(GENERAL_SOURCES), load([NO_ANSWER_SOURCE])


def is_no_answer_gold(gold: list[str]) -> bool:
    return [g.strip() for g in gold] in (["No answer"], ["Insufficient information."])


def compact(cell: Path, judged: tuple[dict[str, bool], dict[str, bool]]) -> dict:
    out = cell / "results_compact.csv"
    by_hop: dict[str, list[float]] = {}
    count = 0
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows(cell):
            answer = row.get("answer") or ""
            gold = row.get("expected_answers") or []
            store = judged[1] if is_no_answer_gold(gold) else judged[0]
            right = store.get(answer_key(row["question"], answer)) if answer.strip() else False
            writer.writerow(
                {
                    "record_id": row["record_id"],
                    "question_type": row["question_type"],
                    "question": row["question"],
                    "expected_answers": "; ".join(gold),
                    "answer": answer,
                    "answered_right": "" if right is None else int(right),
                }
            )
            if right is not None:
                by_hop.setdefault(row["question_type"], []).append(1.0 if right else 0.0)
            count += 1
    return {"cell": cell, "count": count, "by_hop": by_hop, "csv": out}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", nargs="*")
    parser.add_argument("--table")
    args = parser.parse_args()
    cells = [(Path(part) if Path(part).is_absolute() else ROOT / part) for part in args.cells]
    if not cells:
        raise SystemExit("give at least one cell directory")
    judged = verdicts()
    reports = [compact(cell, judged) for cell in cells]
    if args.table:
        table = Path(args.table)
        with table.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["method", "passages", "type", "questions", "answered_right_percent"])
            for report in reports:
                cell = report["cell"]
                for hop in HOP_ORDER + sorted(set(report["by_hop"]) - set(HOP_ORDER)):
                    scores = report["by_hop"].get(hop)
                    if not scores:
                        continue
                    writer.writerow(
                        [
                            cell.parts[-2],
                            cell.name,
                            hop,
                            len(scores),
                            round(100 * mean(scores), 1),
                        ]
                    )
    for report in reports:
        print(report["csv"].relative_to(ROOT), report["count"], "rows")
    if args.table:
        print(table)


if __name__ == "__main__":
    main()

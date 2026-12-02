"""Write compact, shareable copies of saved answer files.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/scripts/compact_results.py CELL [CELL ...]

Each cell gets results_compact.csv with the question, the gold answers, the answer
given and its scores. The prompt, retrieved text, timings and costs are left out.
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
          "answered_right", "exact_match", "f1"]


def rows(path: Path):
    with (path / "results.jsonl").open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


VERDICT_SOURCES = [
    "runs/final500/judge/answers",
    "runs/budget_ladder/judge/answers",
    "runs/nograph/judge/answers",
    "runs/fresh500/judge/answers",
    "runs/qwen/judge/answers",
    "runs/qwen/judge_fair/answers",
    "runs/answer_verdicts/multihop/answers",
    "runs/answer_verdicts/other/answers",
]


def verdicts() -> dict[str, bool]:
    found: dict[str, bool] = {}
    for source in VERDICT_SOURCES:
        folder = ROOT / source
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("verdicts-answers-*.json")):
            for row in json.loads(path.read_text()):
                found[row["id"]] = bool(row["correct"])
    return found


def compact(cell: Path, judged: dict[str, bool]) -> dict:
    out = cell / "results_compact.csv"
    by_hop: dict[str, list[float]] = {}
    count = 0
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows(cell):
            exact = row.get("exact_match")
            answer = row.get("answer") or ""
            key = answer_key(row["question"], answer) if answer.strip() else None
            right = judged.get(key) if key else None
            writer.writerow(
                {
                    "record_id": row["record_id"],
                    "question_type": row["question_type"],
                    "question": row["question"],
                    "expected_answers": "; ".join(row.get("expected_answers") or []),
                    "answer": answer,
                    "answered_right": "" if right is None else int(right),
                    "exact_match": "" if exact is None else int(exact),
                    "f1": "" if row.get("f1") is None else round(row["f1"], 3),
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

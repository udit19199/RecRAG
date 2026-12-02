"""Write compact, shareable copies of saved answer files.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/compact_results.py CELL [CELL ...]

Each cell gets results_compact.csv with the question, the gold answers, the answer
given and its scores. The prompt, retrieved text, timings and costs are left out.
Also writes runs/musique990/results_by_hop.csv for every cell passed in.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/musique990"
HOP_ORDER = ["2hop", "3hop", "4hop"]
FIELDS = ["record_id", "question_type", "question", "expected_answers", "answer", "exact_match", "f1"]


def rows(path: Path):
    with (path / "results.jsonl").open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def compact(cell: Path) -> dict:
    out = cell / "results_compact.csv"
    by_hop: dict[str, list[float]] = {}
    count = 0
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows(cell):
            exact = row.get("exact_match")
            writer.writerow(
                {
                    "record_id": row["record_id"],
                    "question_type": row["question_type"],
                    "question": row["question"],
                    "expected_answers": "; ".join(row.get("expected_answers") or []),
                    "answer": row.get("answer") or "",
                    "exact_match": "" if exact is None else int(exact),
                    "f1": "" if row.get("f1") is None else round(row["f1"], 3),
                }
            )
            if exact is not None:
                by_hop.setdefault(row["question_type"], []).append(exact)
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
    reports = [compact(cell) for cell in cells]
    if args.table:
        table = Path(args.table)
        with table.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["method", "passages", "type", "questions", "exact_match_percent"])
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

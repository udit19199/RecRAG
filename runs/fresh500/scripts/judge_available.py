"""Export every complete fresh500 cell for answer and gold-fact judging."""

import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

from judge_export_fresh import export_answers, export_facts  # noqa: E402

FRESH = ROOT / "runs/fresh500"
BUDGET = ROOT / "runs/budget_ladder/cells/multihop_rag"
METHODS = ["rag", "graphrag", "raptor", "hipporag"]
LEVELS = [10, 20, 50, 100]


def rows(path: Path):
    if not path.exists():
        return
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def retrieval_state(path: Path, expected: int) -> tuple[bool, set[str], set[str]]:
    wanted = set()
    upstream_failed = set()
    count = 0
    for row in rows(path / "retrieval.jsonl") or []:
        count += 1
        wanted.add(row["record_id"])
        if row.get("retrieval_error"):
            upstream_failed.add(row["record_id"])
    return count == expected and len(wanted) == expected, wanted, upstream_failed


def retrieval_complete(path: Path, expected: int) -> bool:
    return retrieval_state(path, expected)[0]


def complete(path: Path, expected: int) -> bool:
    done, wanted, upstream_failed = retrieval_state(path, expected)
    if not done:
        return False
    usable = {
        row["record_id"]
        for row in rows(path / "results.jsonl") or []
        if row["record_id"] in wanted and (row.get("answer") or row["record_id"] in upstream_failed)
    }
    return usable == wanted


def main() -> None:
    lock_path = FRESH / "judge/export.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    fact_dirs = [BUDGET / method / f"k{k}" for method in METHODS for k in (20, 50, 100)]
    answer_dirs = [BUDGET / method / f"k{k}" for method in METHODS for k in (20, 50, 100)]
    fresh_fact_dirs = []
    fresh_answer_dirs = []
    for method in METHODS:
        for k in LEVELS:
            path = FRESH / "cells/multihop_rag" / method / f"k{k}"
            if retrieval_complete(path, 500):
                fresh_fact_dirs.append(path)
            if complete(path, 500):
                fresh_answer_dirs.append(path)
    for cell, expected in [("new500", 500), ("earlier250", 250)]:
        path = FRESH / "cells/multihop_rag/graphrag_nograph" / cell
        if retrieval_complete(path, expected):
            fresh_fact_dirs.append(path)
        if complete(path, expected):
            fresh_answer_dirs.append(path)
    fact_dirs.extend(fresh_fact_dirs)
    answer_dirs.extend(fresh_answer_dirs)
    print("fact cells", len(fact_dirs), "answer cells", len(answer_dirs))
    export_facts(fact_dirs)
    export_answers(answer_dirs)


if __name__ == "__main__":
    main()

"""Export and score the MuSiQue judge work for completed answer cells."""

import fcntl
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

from judge_export_fresh import export_answers, export_facts  # noqa: E402
from evals.subagent_judge import _Result, answer_key, needs_answer_judge  # noqa: E402

MUSIQUE = ROOT / "runs/musique990"
CELLS = [
    MUSIQUE / "cells/rag/k10",
    MUSIQUE / "cells/rag/k20",
    MUSIQUE / "cells/rag/k50",
    MUSIQUE / "cells/rag/k100",
    MUSIQUE / "cells/graphrag/agent",
    MUSIQUE / "cells/graphrag_nograph/agent",
    MUSIQUE / "cells/graphrag_nograph/agent_flex",
    MUSIQUE / "cells/raptor/k20",
    MUSIQUE / "cells/hipporag/k20",
]


def rows(path: Path):
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines() if line.strip()]


def complete(cell: Path) -> bool:
    return len(rows(cell / "retrieval.jsonl")) == 990 and len(rows(cell / "results.jsonl")) == 990


def main() -> None:
    lock_path = MUSIQUE / "judge/export.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cells = [cell for cell in CELLS if complete(cell)]
        print("complete cells", len(cells), [str(cell.relative_to(ROOT)) for cell in cells])
        export_facts(cells)
        export_answers(cells)


def answer_verdicts() -> dict[str, bool]:
    folder = MUSIQUE / "judge/answers"
    verdicts = {}
    for path in sorted(folder.glob("verdicts-answers-*.json")):
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for row in rows:
            if type(row.get("correct")) is bool:
                verdicts.setdefault(row["id"], row["correct"])
    return verdicts


def score() -> None:
    verdicts = answer_verdicts()
    out = {}
    missing_total = 0
    for cell in [cell for cell in CELLS if complete(cell)]:
        types = {}
        missing = 0
        for line in rows(cell / "results.jsonl"):
            row = json.loads(line)
            kind = row.get("question_type") or "all"
            types.setdefault(kind, {"questions": 0, "right": 0})
            types[kind]["questions"] += 1
            hit = row.get("exact_match") == 1
            result = _Result.model_validate(
                {k: row[k] for k in ("record_id", "question", "answer", "expected_answers", "exact_match")}
            )
            if not hit and needs_answer_judge(result):
                key = answer_key(row["question"], row["answer"])
                if key not in verdicts:
                    missing += 1
                else:
                    hit = verdicts[key]
            types[kind]["right"] += int(hit)
        for values in types.values():
            values["pct"] = round(100 * values["right"] / values["questions"], 1)
        item = {"questions": sum(value["questions"] for value in types.values()), "types": types}
        if missing:
            item["missing_verdicts"] = missing
            missing_total += missing
        out[str(cell.relative_to(ROOT))] = item
    folder = MUSIQUE / "judge/answers"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scored.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"cells": len(out), "missing_verdicts": missing_total}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        score()
    else:
        main()

"""Score budget-ladder cells with the final500 answered-right rule.

Exact match; otherwise the Claude Haiku answer verdict for answers that need
one (evals.subagent_judge.needs_answer_judge); abstentions are wrong, except
on Natural Questions where gold "No answer" is matched by the model's
"Insufficient Information" (same rule as runs/final500/scripts/report.py).

Usage (repo root):
    PYTHONPATH=. .venv/bin/python runs/budget_ladder/scripts/score_answers.py \
        runs/budget_ladder/cells/*/*/k100

Writes judge/answers/scored.json beside the verdict files and prints a table.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evals.qa_metrics import normalize_answer  # noqa: E402
from evals.subagent_judge import (ABSTENTION, _Result, answer_key,  # noqa: E402
                                  needs_answer_judge)

JUDGE_DIR = Path("runs/budget_ladder/judge/answers")


def main() -> None:
    verdicts = {}
    for path in sorted(Path("runs/budget_ladder/judge").glob(
            "*/verdicts-answers-*.json")):
        for v in json.loads(path.read_text()):
            if type(v["correct"]) is not bool:
                raise SystemExit(f"invalid verdict in {path}")
            verdicts[v["id"]] = v["correct"]

    out = {}
    for run_dir in map(Path, sys.argv[1:]):
        dataset, method, level = run_dir.parts[-3:]
        rows = [json.loads(line) for line in
                (run_dir / "results.jsonl").read_text().splitlines() if line.strip()]
        missing = []

        def right(row: dict) -> bool:
            if row.get("exact_match") == 1:
                return True
            gold = [normalize_answer(a) for a in row["expected_answers"]]
            if dataset == "natural_questions" and \
                    normalize_answer(row["answer"]) == ABSTENTION:
                return normalize_answer("No answer") in gold
            result = _Result.model_validate({
                k: row[k] for k in
                ("record_id", "question", "answer", "expected_answers", "exact_match")})
            if not needs_answer_judge(result):
                return False
            key = answer_key(row["question"], row["answer"])
            if key not in verdicts:
                missing.append(key)
                return False
            return verdicts[key]

        types = {}
        for row in rows:
            t = row.get("question_type") or "all"
            types.setdefault(t, []).append(row)
        cell = {"questions": len(rows), "types": {}}
        for t, pool in sorted(types.items()):
            n = sum(right(r) for r in pool)
            cell["types"][t] = {"questions": len(pool), "right": n,
                                "pct": round(100 * n / len(pool), 1)}
        if missing:
            cell["missing_verdicts"] = len(missing)
        out[f"{dataset}/{method}/{level}"] = cell
        pct = ", ".join(f"{t} {b['pct']}" for t, b in cell["types"].items())
        print(f"{dataset:18} {method:9} {level:5} {cell['questions']:4}q  {pct}"
              + (f"  MISSING {len(missing)}" if missing else ""))

    (JUDGE_DIR / "scored.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

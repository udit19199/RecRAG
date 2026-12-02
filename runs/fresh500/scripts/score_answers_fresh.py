"""Score answered-right for fresh500 cell folders with Haiku verdicts."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.subagent_judge import _Result, answer_key, needs_answer_judge  # noqa: E402

OUT = ROOT / "runs/fresh500/judge/answers"
SOURCES = [
    ROOT / "runs/final500/judge/answers",
    ROOT / "runs/budget_ladder/judge/answers",
    ROOT / "runs/nograph/judge/answers",
    OUT,
]



def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)

def load_verdicts() -> dict[str, bool]:
    verdicts = {}
    for source in SOURCES:
        if not source.exists():
            continue
        for path in sorted(source.glob("verdicts-answers-*.json")):
            try:
                rows = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            for row in rows:
                if type(row.get("correct")) is bool:
                    verdicts.setdefault(row["id"], row["correct"])
    return verdicts


def right(row: dict, verdicts: dict[str, bool]) -> bool:
    if row.get("exact_match") == 1:
        return True
    result = _Result.model_validate(
        {k: row[k] for k in ("record_id", "question", "answer", "expected_answers", "exact_match")}
    )
    if not needs_answer_judge(result):
        return False
    key = answer_key(row["question"], row["answer"])
    if key not in verdicts:
        raise KeyError(key)
    return verdicts[key]


def score_dirs(run_dirs: list[Path]) -> dict:
    verdicts = load_verdicts()
    out = {}
    for run_dir in run_dirs:
        missing = []
        types = {}
        count = 0
        with (run_dir / "results.jsonl").open() as handle:
            rows = (json.loads(line) for line in handle if line.strip())
            for row in rows:
                count += 1
                kind = row.get("question_type") or "all"
                try:
                    hit = right(row, verdicts)
                except KeyError as exc:
                    missing.append(str(exc))
                    hit = False
                types.setdefault(kind, {"questions": 0, "right": 0})
                types[kind]["questions"] += 1
                types[kind]["right"] += int(hit)
        for values in types.values():
            values["pct"] = round(100 * values["right"] / values["questions"], 1)
        cell = {"questions": count, "types": types}
        if missing:
            cell["missing_verdicts"] = len(missing)
        out[str(run_dir)] = cell
    OUT.mkdir(parents=True, exist_ok=True)
    write_text_atomic(OUT / "scored.json", json.dumps(out, indent=1))
    return out


def main() -> None:
    out = score_dirs([Path(arg) for arg in sys.argv[1:]])
    for cell, data in sorted(out.items()):
        print(cell, json.dumps(data["types"], sort_keys=True), "missing" if "missing_verdicts" in data else "")


if __name__ == "__main__":
    main()

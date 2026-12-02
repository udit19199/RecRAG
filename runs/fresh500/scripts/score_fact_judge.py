"""Score fresh500 gold-fact verdicts into per_question.jsonl."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import JudgeTask, JudgeVerdict, _verified  # noqa: E402

OUT = ROOT / "runs/fresh500/judge"



def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)

def verdict_files(folder: Path):
    if not folder.exists():
        return
    for path in sorted(folder.glob("verdict-*.json")):
        if path.name == "verdict-reused.json":
            continue
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for row in rows:
            yield path, row


def add_verdicts(verdicts: dict[str, JudgeVerdict], folder: Path) -> int:
    duplicates = 0
    for _, row in verdict_files(folder) or []:
        verdict = JudgeVerdict.model_validate(row)
        if verdict.id in verdicts:
            duplicates += 1
            continue
        verdicts[verdict.id] = verdict
    reused_path = folder / "verdict-reused.json"
    if reused_path.exists():
        for row in json.loads(reused_path.read_text()):
            verdict = JudgeVerdict.model_validate(row)
            if verdict.id in verdicts:
                duplicates += 1
                continue
            verdicts[verdict.id] = verdict
    return duplicates


def main() -> None:
    central = OUT / "judge"
    links = [
        json.loads(line)
        for line in (central / "links.jsonl").read_text().splitlines()
        if line.strip()
    ]
    needed = {link["task"] for link in links}
    verdicts: dict[str, JudgeVerdict] = {}
    duplicates = add_verdicts(verdicts, central)
    duplicates += add_verdicts(verdicts, OUT / "judge_pending")

    seen_tasks = set()
    per_task = {}
    for folder in (OUT / "judge_pending", central):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("items-*.json")):
            for item in json.loads(path.read_text())["items"]:
                task_id = item["id"]
                if task_id not in needed:
                    continue
                seen_tasks.add(task_id)
                if task_id in per_task or task_id not in verdicts:
                    continue
                task = JudgeTask.model_validate(item)
                verdict = verdicts[task_id]
                labels = sorted(label for gold in task.gold for label in gold["facts"])
                if sorted(fact.fact for fact in verdict.facts) != labels:
                    raise ValueError(f"{path}: {task_id} fact labels differ")
                facts = []
                for fact in verdict.facts:
                    checks = [_verified(quote, task.items) for quote in fact.evidence]
                    facts.append(
                        {
                            "fact": fact.fact,
                            "judged": fact.status,
                            "found": fact.status == "stated" and any(checks),
                            "quotes": len(checks),
                            "unverified_quotes": checks.count(False),
                        }
                    )
                per_task[task_id] = facts
    missing_objects = needed - seen_tasks
    if missing_objects:
        raise ValueError(f"linked task objects missing: {sorted(missing_objects)[:3]}")

    missing = needed - set(per_task)
    if missing:
        print(f"warning: no verdict for {len(missing)} tasks yet; scoring the completed ones")
    rows = []
    for link in links:
        if link["task"] not in per_task:
            continue
        facts = per_task[link["task"]]
        rows.append({**link, "share": sum(f["found"] for f in facts) / len(facts), "facts": facts})
    keys = Counter((row["run"], row["record_id"]) for row in rows)
    duplicated = sorted(key for key, count in keys.items() if count > 1)
    if duplicated:
        raise ValueError(f"duplicate scored question links: {duplicated[:3]}")
    write_text_atomic(OUT / "per_question.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    by_run = {}
    for row in rows:
        by_run.setdefault((row["run"], row["question_type"]), []).append(row["share"])
    print("run | type | questions | gold facts found >=50% / >=75% / 100%")
    for (run, kind), shares in sorted(by_run.items()):
        counts = [sum(s >= level - 1e-9 for s in shares) for level in (0.5, 0.75, 1.0)]
        print(f"{run} | {kind} | {len(shares)} | {counts[0]} / {counts[1]} / {counts[2]}")
    judged = Counter(f["judged"] for facts in per_task.values() for f in facts)
    unverified = sum(
        f["judged"] == "stated" and not f["found"] for facts in per_task.values() for f in facts
    )
    print(f"judge statuses {dict(judged)}; stated but quote not found: {unverified}; duplicate verdicts skipped: {duplicates}")


if __name__ == "__main__":
    main()

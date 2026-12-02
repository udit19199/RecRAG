"""Score fresh500 gold-fact verdicts into per_question.jsonl."""

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import JudgeTask, JudgeVerdict, _verified  # noqa: E402

OUT = ROOT / "runs/fresh500/judge"


def main() -> None:
    central = OUT / "judge"
    tasks = {}
    for folder in (OUT / "judge_pending", central):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("items-*.json")):
            for item in json.loads(path.read_text())["items"]:
                tasks[item["id"]] = JudgeTask.model_validate(item)
    verdicts: dict[str, JudgeVerdict] = {}
    duplicates = 0
    for folder in (central, OUT / "judge_pending"):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("verdict-*.json")):
            if path.name == "verdict-reused.json":
                continue
            try:
                rows = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            for row in rows:
                verdict = JudgeVerdict.model_validate(row)
                if verdict.id not in tasks:
                    continue
                labels = sorted(label for gold in tasks[verdict.id].gold for label in gold["facts"])
                if sorted(fact.fact for fact in verdict.facts) != labels:
                    raise ValueError(f"{path}: {verdict.id} fact labels differ")
                if verdict.id in verdicts:
                    duplicates += 1
                    continue
                verdicts[verdict.id] = verdict
    reused_path = central / "verdict-reused.json"
    if reused_path.exists():
        for row in json.loads(reused_path.read_text()):
            verdict = JudgeVerdict.model_validate(row)
            if verdict.id not in tasks:
                continue
            labels = sorted(label for gold in tasks[verdict.id].gold for label in gold["facts"])
            if sorted(fact.fact for fact in verdict.facts) != labels:
                raise ValueError(f"{reused_path}: {verdict.id} fact labels differ")
            if verdict.id in verdicts:
                duplicates += 1
                continue
            verdicts[verdict.id] = verdict
    missing = set(tasks) - set(verdicts)
    if missing:
        print(f"warning: no verdict for {len(missing)} tasks yet; scoring the completed ones")
    per_task = {}
    for task_id, verdict in verdicts.items():
        items = tasks[task_id].items
        facts = []
        for fact in verdict.facts:
            checks = [_verified(quote, items) for quote in fact.evidence]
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
    rows = []
    for line in (central / "links.jsonl").read_text().splitlines():
        link = json.loads(line)
        if link["task"] not in per_task:
            continue
        facts = per_task[link["task"]]
        rows.append({**link, "share": sum(f["found"] for f in facts) / len(facts), "facts": facts})
    keys = Counter((row["run"], row["record_id"]) for row in rows)
    duplicated = sorted(key for key, count in keys.items() if count > 1)
    if duplicated:
        raise ValueError(f"duplicate scored question links: {duplicated[:3]}")
    (OUT / "per_question.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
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

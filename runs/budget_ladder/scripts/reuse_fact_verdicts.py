import argparse
import hashlib
import json
from pathlib import Path

from evals.haiku_fact_judge import (
    JUDGE_GUIDE,
    PROMPT_VERSION,
    JudgeTask,
    JudgeVerdict,
    _verified,
    render_task,
)


def signature(task: JudgeTask) -> str:
    value = json.dumps([task.gold, sorted(task.items)], sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    source_tasks: dict[str, JudgeTask] = {}
    source_verdicts: dict[str, JudgeVerdict] = {}
    for source in args.sources:
        tasks: dict[str, JudgeTask] = {}
        for path in sorted(source.glob("items-[0-9]*.json")):
            batch = json.loads(path.read_text())
            if batch.get("prompt_version") != PROMPT_VERSION or batch.get("guide") != JUDGE_GUIDE:
                raise ValueError(f"Different judge instructions: {path}")
            for row in batch["items"]:
                task = JudgeTask.model_validate(row)
                tasks[task.id] = task
        for path in sorted(source.glob("verdict-*.json")):
            for row in json.loads(path.read_text()):
                verdict = JudgeVerdict.model_validate(row)
                if verdict.id not in tasks:
                    continue
                task = tasks[verdict.id]
                labels = sorted(label for gold in task.gold for label in gold["facts"])
                if sorted(f.fact for f in verdict.facts) != labels:
                    raise ValueError(f"Incomplete fact verdict: {path}, {verdict.id}")
                key = signature(task)
                source_tasks[key] = task
                source_verdicts[key] = verdict
    reused: dict[str, JudgeVerdict] = {}
    provenance: dict[str, str] = {}
    pending_count = 0
    for path in sorted(args.target.glob("items-*.json")):
        pending: list[JudgeTask] = []
        for row in json.loads(path.read_text())["items"]:
            task = JudgeTask.model_validate(row)
            key = signature(task)
            if key not in source_verdicts:
                pending.append(task)
                continue
            old_task = source_tasks[key]
            verdict = source_verdicts[key].model_copy(deep=True)
            provenance[task.id] = verdict.id
            verdict.id = task.id
            positions = {text: i for i, text in enumerate(task.items, 1)}
            for fact in verdict.facts:
                for quote in fact.evidence:
                    was_verified = _verified(quote, old_task.items)
                    quote.item = positions[old_task.items[quote.item - 1]]
                    if _verified(quote, task.items) != was_verified:
                        raise ValueError(f"Quote verification changed: {task.id}")
            reused[task.id] = verdict
        if pending:
            pending_count += len(pending)
            path.with_name(path.name.replace("items-", "pending-")).with_suffix(".md").write_text(
                f"Prompt version {PROMPT_VERSION}\n\n{JUDGE_GUIDE}\n\n"
                f"This file has {len(pending)} items.\n\n"
                + "\n".join(render_task(task) for task in pending)
            )
    (args.target / "verdict-reused.json").write_text(
        json.dumps([v.model_dump() for v in reused.values()], indent=1)
    )
    (args.target / "reuse-provenance.json").write_text(json.dumps(provenance, indent=1))
    print(f"Reused {len(reused)} exact-evidence verdicts; {pending_count} tasks need Haiku")


if __name__ == "__main__":
    main()

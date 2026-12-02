"""Export answer and gold-fact judge work for fresh500 and its earlier-500 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import (  # noqa: E402
    JUDGE_GUIDE,
    PROMPT_VERSION,
    JudgeTask,
    JudgeVerdict,
    _hash,
    _verified,
    _write_judge_batches,
    answer_items as fact_answer_items,
    load_claims,
    render_task,
)
from evals.retrieval_quality import load_run  # noqa: E402
from evals.subagent_judge import JudgeItems, _Result, answer_key, needs_answer_judge  # noqa: E402

OUT = ROOT / "runs/fresh500/judge"
FACT_SOURCES = [
    ROOT / "runs/final500/judge/judge",
    ROOT / "runs/nograph/judge/judge",
    ROOT / "runs/heldout400/haiku_rejudge_agentic/judge",
    ROOT / "runs/budget_ladder/judge/gaps-agent-fill100/judge",
    ROOT / "runs/budget_ladder/judge/gaps-top200/judge",
]
ANSWER_SOURCES = [
    ROOT / "runs/final500/judge/answers",
    ROOT / "runs/budget_ladder/judge/answers",
    ROOT / "runs/nograph/judge/answers",
]


def relpath(path: Path) -> str:
    resolved = path.resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def signature(task: JudgeTask) -> str:
    value = json.dumps([task.gold, sorted(task.items)], sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def item_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_all_claims() -> dict[str, list[list[str]]]:
    claims = load_claims(ROOT / "runs/final500/judge")
    claims.update(load_claims(OUT))
    return claims


def read_central_tasks() -> dict[str, JudgeTask]:
    folder = OUT / "judge"
    return {
        item["id"]: JudgeTask.model_validate(item)
        for path in sorted(folder.glob("items-*.json"))
        for item in json.loads(path.read_text())["items"]
    }


def read_tasks(folder: Path) -> dict[str, JudgeTask]:
    if not folder.exists():
        return {}
    return {
        item["id"]: JudgeTask.model_validate(item)
        for path in sorted(folder.glob("items-*.json"))
        for item in json.loads(path.read_text())["items"]
    }


def read_pending_tasks() -> set[str]:
    return set(read_tasks(OUT / "judge_pending"))


def verdict_rows(folder: Path, pattern: str):
    if not folder.exists():
        return
    for path in sorted(folder.glob(pattern)):
        if path.name == "verdict-reused.json":
            continue
        try:
            for row in json.loads(path.read_text()):
                yield path, row
        except json.JSONDecodeError:
            continue


def covered_fact_tasks() -> set[str]:
    tasks = {**read_tasks(OUT / "judge_pending"), **read_central_tasks()}
    covered = set()
    for folder in (OUT / "judge", OUT / "judge_pending"):
        for _, row in verdict_rows(folder, "verdict-*.json") or []:
            try:
                verdict = JudgeVerdict.model_validate(row)
                task = tasks[verdict.id]
            except Exception:
                continue
            labels = sorted(label for gold in task.gold for label in gold["facts"])
            if sorted(fact.fact for fact in verdict.facts) == labels:
                covered.add(verdict.id)
    return covered


def fact_reuse_index() -> dict[str, dict]:
    cache = OUT / "fact-reuse-index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    index: dict[str, dict] = {}
    for source in FACT_SOURCES:
        if not source.exists():
            continue
        tasks: dict[str, JudgeTask] = {}
        for path in sorted(source.glob("items-[0-9]*.json")):
            batch = json.loads(path.read_text())
            if batch.get("prompt_version") != PROMPT_VERSION or batch.get("guide") != JUDGE_GUIDE:
                continue
            for row in batch["items"]:
                task = JudgeTask.model_validate(row)
                tasks[task.id] = task
        for path in sorted(source.glob("verdict-*.json")):
            try:
                rows = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            for row in rows:
                try:
                    verdict = JudgeVerdict.model_validate(row)
                except Exception:
                    continue
                task = tasks.get(verdict.id)
                if task is None:
                    continue
                labels = sorted(label for gold in task.gold for label in gold["facts"])
                if sorted(fact.fact for fact in verdict.facts) != labels:
                    continue
                index.setdefault(
                    signature(task),
                    {
                        "order": [item_hash(text) for text in task.items],
                        "verdict": verdict.model_dump(),
                        "source": relpath(source),
                    },
                )
    cache.write_text(json.dumps(index))
    return index


def adapt_verdict(task: JudgeTask, found: dict) -> JudgeVerdict:
    verdict = JudgeVerdict.model_validate(found["verdict"]).model_copy(deep=True)
    verdict.id = task.id
    positions = {item_hash(text): number for number, text in enumerate(task.items, 1)}
    for fact in verdict.facts:
        for quote in fact.evidence:
            if not 1 <= quote.item <= len(found["order"]):
                raise ValueError(f"bad source item number in {task.id}")
            quote.item = positions[found["order"][quote.item - 1]]
            if not _verified(quote, task.items):
                raise ValueError(f"reused quote does not verify in {task.id}")
    return verdict


def export_facts(run_dirs: list[Path]) -> None:
    claims = load_all_claims()
    central_folder = OUT / "judge"
    pending_folder = OUT / "judge_pending"
    central_folder.mkdir(parents=True, exist_ok=True)
    pending_folder.mkdir(parents=True, exist_ok=True)
    links_path = central_folder / "links.jsonl"
    old_links = links_path.read_text().splitlines() if links_path.exists() else []
    linked_rows = [json.loads(line) for line in old_links if line.strip()]
    linked = {(row["run"], row["record_id"]) for row in linked_rows}
    existing = {**read_tasks(pending_folder), **read_central_tasks()}
    missing_linked_tasks = {row["task"] for row in linked_rows} - set(existing)
    tasks: dict[str, JudgeTask] = {}
    links = []
    for run_dir in run_dirs:
        for saved in load_run(run_dir):
            key = (relpath(run_dir), saved.record_id)
            if not saved.supporting_sentences:
                continue
            facts = claims[saved.record_id]
            gold = [
                {
                    "sentence": sentence,
                    "facts": {f"{s}.{f}": fact for f, fact in enumerate(facts[s])},
                }
                for s, sentence in enumerate(saved.supporting_sentences)
            ]
            items = fact_answer_items(saved)
            task_id = _hash(saved.record_id, json.dumps(gold), *items)
            already_linked = key in linked
            if already_linked and task_id not in missing_linked_tasks:
                continue
            if task_id not in existing:
                tasks.setdefault(task_id, JudgeTask(id=task_id, gold=gold, items=items))
            if not already_linked:
                links.append(
                    {
                        "run": relpath(run_dir),
                        "method": saved.method,
                        "record_id": saved.record_id,
                        "question_type": saved.question_type,
                        "task": task_id,
                    }
                )
    new_tasks = list(tasks.values())

    covered = covered_fact_tasks()
    already_pending = read_pending_tasks()
    reuse_index = fact_reuse_index()
    reused_path = central_folder / "verdict-reused.json"
    reused = []
    seen_reused = set()
    if reused_path.exists():
        for row in json.loads(reused_path.read_text()):
            reused.append(row)
            seen_reused.add(row["id"])
    provenance_path = central_folder / "reuse-provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    pending: list[JudgeTask] = []
    reused_tasks: list[JudgeTask] = []
    reused_new = 0
    for task in new_tasks:
        task_id = task.id
        if task_id in covered or task_id in seen_reused or task_id in already_pending:
            continue
        found = reuse_index.get(signature(task))
        if found:
            verdict = adapt_verdict(task, found)
            reused.append(verdict.model_dump())
            seen_reused.add(task_id)
            provenance[task_id] = found["source"]
            reused_tasks.append(task)
            reused_new += 1
        else:
            pending.append(task)
    reused_path.write_text(json.dumps(reused, indent=1))
    provenance_path.write_text(json.dumps(provenance, indent=1))
    random.Random(20261113).shuffle(reused_tasks)
    first_reused = 1 + max((int(p.stem.split("-")[1]) for p in central_folder.glob("items-*.json")), default=-1)
    _write_judge_batches(central_folder, reused_tasks, 60000, first_reused)
    random.Random(20261113).shuffle(pending)
    first_pending = 1 + max(
        (int(p.stem.split("-")[1]) for p in pending_folder.glob("items-*.json")), default=-1
    )
    _write_judge_batches(pending_folder, pending, 60000, first_pending)
    links_path.write_text(
        "".join(line + "\n" for line in old_links)
        + "".join(json.dumps(link) + "\n" for link in links)
    )
    print(
        json.dumps(
            {
                "links_added": len(links),
                "new_tasks": len(new_tasks),
                "reused_new": reused_new,
                "pending_exported": len(pending),
                "covered_before": len(covered),
            },
            indent=1,
        )
    )


def answer_verdicts() -> dict[str, bool]:
    verdicts = {}
    for source in [*ANSWER_SOURCES, OUT / "answers"]:
        if not source.exists():
            continue
        for path in sorted(source.glob("verdicts-answers-*.json")):
            try:
                rows = json.loads(path.read_text())
            except json.JSONDecodeError:
                continue
            for row in rows:
                if type(row.get("correct")) is bool:
                    verdicts[row["id"]] = row["correct"]
    return verdicts


def exported_answer_items() -> set[str]:
    folder = OUT / "answers"
    if not folder.exists():
        return set()
    return {
        item["id"]
        for path in sorted(folder.glob("items-answers-*.json"))
        for item in json.loads(path.read_text())["answers"]
    }


def export_answers(run_dirs: list[Path]) -> None:
    folder = OUT / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    verdicts = answer_verdicts()
    exported = exported_answer_items()
    items = []
    seen = set()
    for run_dir in run_dirs:
        path = run_dir / "results.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            result = _Result.model_validate_json(line)
            key = answer_key(result.question, result.answer)
            if not needs_answer_judge(result) or key in verdicts or key in exported or key in seen:
                continue
            seen.add(key)
            items.append(
                {
                    "id": key,
                    "kind": "answer",
                    "question": result.question,
                    "gold_answers": result.expected_answers,
                    "model_answer": result.answer,
                }
            )
    random.Random(20261113).shuffle(items)
    first = 1 + max(
        (int(p.stem.rsplit("-", 1)[1]) for p in folder.glob("items-answers-*.json")),
        default=-1,
    )
    from evals.subagent_judge import AnswerItem

    for number, start in enumerate(range(0, len(items), 60), start=first):
        chunk = [AnswerItem.model_validate(item) for item in items[start : start + 60]]
        (folder / f"items-answers-{number:03d}.json").write_text(
            JudgeItems(answers=chunk, evidence=[]).model_dump_json(indent=1)
        )
    print(json.dumps({"answer_items_exported": len(items), "first_file": first if items else None}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["facts", "answers"])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "facts":
        export_facts(args.run_dirs)
    else:
        export_answers(args.run_dirs)


if __name__ == "__main__":
    main()

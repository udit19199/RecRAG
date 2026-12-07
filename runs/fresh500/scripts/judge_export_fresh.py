"""Export answer and gold-fact judge work for fresh500 and its earlier-500 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    answer_items as fact_answer_items,
    load_claims,
    render_task,
)
from benchmark import SavedRetrieval  # noqa: E402
from evals.subagent_judge import JudgeItems, _Result, answer_key, needs_answer_judge  # noqa: E402

OUT = Path(os.environ.get("RECRAG_FACT_OUT") or (ROOT / "runs/fresh500/judge"))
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
    ROOT / "runs/judge_paper/answers",
    ROOT / "runs/answer_verdicts/multihop/answers",
    ROOT / "runs/answer_verdicts/other/answers",
    ROOT / "runs/answer_verdicts/paper_backfill/answers",
    ROOT / "runs/qwen/judge/answers",
    ROOT / "runs/qwen/judge_fair/answers",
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
        try:
            for row in json.loads(path.read_text()):
                yield path, row
        except json.JSONDecodeError:
            continue


def fact_labels(task: JudgeTask) -> list[str]:
    return sorted(label for gold in task.gold for label in gold["facts"])


def scan_fact_tasks() -> tuple[set[str], set[str]]:
    verdict_labels = {}
    for folder in (OUT / "judge", OUT / "judge_pending"):
        for _, row in verdict_rows(folder, "verdict-*.json") or []:
            try:
                verdict = JudgeVerdict.model_validate(row)
            except Exception:
                continue
            verdict_labels.setdefault(verdict.id, set()).add(
                tuple(sorted(fact.fact for fact in verdict.facts))
            )
    existing = set()
    covered = set()
    for folder in (OUT / "judge_pending", OUT / "judge"):
        if not folder.exists():
            continue
        for path in sorted(folder.glob("items-*.json")):
            for item in json.loads(path.read_text())["items"]:
                task = JudgeTask.model_validate(item)
                existing.add(task.id)
                if tuple(fact_labels(task)) in verdict_labels.get(task.id, set()):
                    covered.add(task.id)
    return existing, covered


def covered_fact_tasks() -> set[str]:
    return scan_fact_tasks()[1]


def fact_reuse_index() -> dict[str, dict]:
    if os.environ.get("RECRAG_FACT_NO_REUSE") == "1":
        return {}
    musique_central = ROOT / "runs/musique990/judge/judge_pending"
    use_musique = OUT.resolve() == (ROOT / "runs/musique990/judge").resolve()
    cache = OUT / ("fact-reuse-index-v3.json" if use_musique else "fact-reuse-index.json")
    if cache.exists():
        return json.loads(cache.read_text())
    index: dict[str, dict] = {}
    sources = list(FACT_SOURCES)
    if use_musique:
        sources.insert(0, musique_central)
    for source in sources:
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


def saved_task(saved: SavedRetrieval, claims: dict[str, list[list[str]]]) -> JudgeTask:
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
    return JudgeTask(id=task_id, gold=gold, items=items)


def saved_rows_with_offsets(path: Path):
    with path.open("rb") as handle:
        while True:
            offset = handle.tell()
            line = handle.readline()
            if not line:
                return
            if line.strip():
                yield offset, line


def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)


def write_fact_batch(folder: Path, number: int, batch: list[JudgeTask]) -> None:
    name = f"items-{number:03d}"
    write_text_atomic(
        folder / f"{name}.json",
        json.dumps(
            {
                "prompt_version": PROMPT_VERSION,
                "guide": JUDGE_GUIDE,
                "items": [task.model_dump() for task in batch],
            },
            ensure_ascii=False,
            indent=1,
        ),
    )
    write_text_atomic(
        folder / f"{name}.md",
        f"Prompt version {PROMPT_VERSION}\n\n{JUDGE_GUIDE}\n\n"
        f"This file has {len(batch)} items.\n\n"
        + "\n".join(render_task(task) for task in batch),
    )


class FactBatchWriter:
    def __init__(self, folder: Path, first: int, max_chars: int):
        self.folder = folder
        self.number = first
        self.max_chars = max_chars
        self.batch = []
        self.used = 0
        self.count = 0

    def add(self, task: JudgeTask) -> None:
        size = sum(len(text) for text in task.items)
        if self.batch and self.used + size > self.max_chars:
            self.flush()
        self.batch.append(task)
        self.used += size

    def flush(self) -> None:
        if not self.batch:
            return
        write_fact_batch(self.folder, self.number, self.batch)
        self.count += len(self.batch)
        self.number += 1
        self.batch = []
        self.used = 0

    def close(self) -> int:
        self.flush()
        return self.count


def first_item_number(folder: Path) -> int:
    return 1 + max((int(p.stem.split("-")[1]) for p in folder.glob("items-*.json")), default=-1)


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
    existing, covered = scan_fact_tasks()
    missing_linked_tasks = {row["task"] for row in linked_rows} - existing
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

    links = []
    pending_descriptors = []
    reused_descriptors = []
    handled = set(existing)
    new_count = 0
    reused_new = 0
    for run_dir in run_dirs:
        retrieval_path = run_dir / "retrieval.jsonl"
        if not retrieval_path.exists():
            continue
        for offset, line in saved_rows_with_offsets(retrieval_path):
            saved = SavedRetrieval.model_validate_json(line)
            key = (relpath(run_dir), saved.record_id)
            if not saved.supporting_sentences:
                continue
            task = saved_task(saved, claims)
            already_linked = key in linked
            if already_linked and task.id not in missing_linked_tasks:
                continue
            if not already_linked:
                links.append(
                    {
                        "run": relpath(run_dir),
                        "method": saved.method,
                        "record_id": saved.record_id,
                        "question_type": saved.question_type,
                        "task": task.id,
                    }
                )
            if task.id in handled:
                continue
            handled.add(task.id)
            new_count += 1
            descriptor = {
                "path": retrieval_path,
                "offset": offset,
                "signature": signature(task),
            }
            found = reuse_index.get(descriptor["signature"])
            if task.id in covered:
                continue
            already_reused = task.id in seen_reused
            if already_reused or found:
                if not already_reused:
                    verdict = adapt_verdict(task, found)
                    reused.append(verdict.model_dump())
                    seen_reused.add(task.id)
                    provenance[task.id] = found["source"]
                    reused_new += 1
                reused_descriptors.append(descriptor)
            else:
                pending_descriptors.append(descriptor)

    handles = {}

    def rebuild(descriptor: dict) -> JudgeTask:
        path = descriptor["path"]
        if path not in handles:
            handles[path] = path.open("rb")
        handle = handles[path]
        handle.seek(descriptor["offset"])
        saved = SavedRetrieval.model_validate_json(handle.readline())
        return saved_task(saved, claims)

    write_text_atomic(reused_path, json.dumps(reused, indent=1))
    write_text_atomic(provenance_path, json.dumps(provenance, indent=1))
    random.Random(20261113).shuffle(reused_descriptors)
    reused_writer = FactBatchWriter(central_folder, first_item_number(central_folder), 60000)
    for descriptor in reused_descriptors:
        reused_writer.add(rebuild(descriptor))
    reused_written = reused_writer.close()

    random.Random(20261113).shuffle(pending_descriptors)
    pending_writer = FactBatchWriter(pending_folder, first_item_number(pending_folder), 60000)
    for descriptor in pending_descriptors:
        pending_writer.add(rebuild(descriptor))
    pending_written = pending_writer.close()
    for handle in handles.values():
        handle.close()

    write_text_atomic(
        links_path,
        "".join(line + "\n" for line in old_links)
        + "".join(json.dumps(link) + "\n" for link in links),
    )
    print(
        json.dumps(
            {
                "links_added": len(links),
                "new_tasks": new_count,
                "reused_new": reused_new,
                "pending_exported": pending_written,
                "reused_items_written": reused_written,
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
        with path.open() as handle:
            lines = (line for line in handle if line.strip())
            for line in lines:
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
        write_text_atomic(
            folder / f"items-answers-{number:03d}.json",
            JudgeItems(answers=chunk, evidence=[]).model_dump_json(indent=1),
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

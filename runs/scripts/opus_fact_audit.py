"""Opus audit of the MuSiQue gold-fact verdicts (the other three datasets were audited
in runs/final500/judge/audit).

Sample: 120 tasks drawn from runs/musique990/judge/judge/links.jsonl, batched through
Relay so it runs in minutes, not hours.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/scripts/opus_fact_audit.py sample [--count 120]
  PYTHONPATH=. .venv/bin/python runs/scripts/opus_fact_audit.py run [--workers 4]
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import JudgeTask, normalize  # noqa: E402


def quote_in_items(quote: str, items: list[str]) -> bool:
    text = normalize(quote or "")
    return bool(text) and any(text in normalize(item) for item in items)

OUT = ROOT / "runs/audit/opus_2026-12-04/facts"
CENTRAL = ROOT / "runs/musique990/judge/judge"
RELAY = "http://127.0.0.1:8317/v1/messages"
MODEL = "claude-opus-5-5"
BATCH = 6


def task_files():
    for folder in (ROOT / "runs/musique990/judge/judge_pending", CENTRAL):
        for path in sorted(folder.glob("items-*.json")):
            yield path


def sample(count: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = {
        link["task"]
        for link in (json.loads(line) for line in (CENTRAL / "links.jsonl").read_text().splitlines() if line.strip())
    }
    by_id = {}
    for path in task_files():
        for item in json.loads(path.read_text())["items"]:
            if item["id"] in wanted and item["id"] not in by_id:
                by_id[item["id"]] = item
    ids = sorted(by_id)
    rng = random.Random(20261204)
    picked = [by_id[i] for i in rng.sample(ids, min(count, len(ids)))]
    (OUT / "tasks.json").write_text(json.dumps(picked, indent=1))
    print(json.dumps({"available": len(ids), "picked": len(picked)}))


def key() -> str:
    import yaml

    return yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())["access"]["api-keys"][0]


def ask(tasks: list[dict]) -> list[dict]:
    guide = (
        "You check whether retrieved text states the facts of gold evidence sentences.\n"
        "Use only the retrieved items. Do not use outside knowledge. Plain rewording, synonyms and "
        "different formatting are fine.\n"
        "For every fact return one object: {\"id\": task id, \"facts\": {\"<fact id>\": "
        "{\"status\": \"stated\"|\"missing\"|\"contradicted\", \"quote\": \"<verbatim span>\"}}}\n"
        "A quote must be copied character for character from the items; use \"\" when missing.\n"
        "Return a JSON array with one object per task, and skip none."
    )
    payload = [
        {"id": task["id"], "gold": task["gold"], "items": task["items"]} for task in tasks
    ]
    prompt = f"{guide}\n\nTasks:\n{json.dumps(payload, ensure_ascii=False)}"
    response = requests.post(
        RELAY,
        headers={
            "Authorization": f"Bearer {key()}",
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json={"model": MODEL, "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]},
        timeout=1200,
    )
    response.raise_for_status()
    text = "".join(part.get("text", "") for part in response.json()["content"])
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        raise ValueError(f"no JSON array: {text[:200]}")
    return json.loads(match.group(0))


def run(workers: int) -> None:
    tasks = json.loads((OUT / "tasks.json").read_text())
    batches = [tasks[i : i + BATCH] for i in range(0, len(tasks), BATCH)]
    done = OUT / "verdicts"
    done.mkdir(parents=True, exist_ok=True)

    def one(index: int) -> int:
        path = done / f"batch-{index:03d}.json"
        if path.exists():
            return index
        for _ in range(3):
            try:
                path.write_text(json.dumps(ask(batches[index])))
                return index
            except Exception as exc:  # noqa: BLE001
                print(f"batch {index}: {repr(exc)[:150]}", flush=True)
        return index

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, range(len(batches))))
    report()


def haiku_labels() -> dict[tuple[str, str], tuple[str, bool]]:
    labels = {}
    for path in sorted((ROOT / "runs/musique990/judge/judge_pending").glob("verdict-*.json")):
        for row in json.loads(path.read_text()):
            for fact in row.get("facts", []):
                labels[(row["id"], fact["fact"])] = (
                    fact["status"],
                    bool(fact.get("evidence")),
                )
    return labels


def report() -> None:
    tasks = {task["id"]: task for task in json.loads((OUT / "tasks.json").read_text())}
    verdicts = {}
    for path in sorted((OUT / "verdicts").glob("batch-*.json")):
        for row in json.loads(path.read_text()):
            verdicts[row["id"]] = row
    haiku = haiku_labels()
    agree = 0
    total = 0
    unverified = 0
    for task_id, row in verdicts.items():
        task = JudgeTask.model_validate(tasks[task_id])
        facts = row.get("facts", {})
        for gold in task.gold:
            for label in gold["facts"]:
                if label not in facts:
                    continue
                status = facts[label].get("status", "missing")
                quote = facts[label].get("quote") or ""
                opus_found = status == "stated" and quote_in_items(quote, task.items)
                if status == "stated" and not opus_found:
                    unverified += 1
                key_ = (task_id, label)
                if key_ in haiku:
                    haiku_found = haiku[key_][0] == "stated" and haiku[key_][1]
                    total += 1
                    agree += int(haiku_found == opus_found)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "tasks": len(verdicts),
        "facts": total,
        "agreement": round(agree / total, 4) if total else None,
        "opus_stated_quote_unverified": unverified,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "sample":
        sample(int(sys.argv[sys.argv.index("--count") + 1]) if "--count" in sys.argv else 120)
    elif command == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4)
    elif command == "report":
        report()
    else:
        raise SystemExit("give sample, run or report")
"""Opus audit of the whole result set, batched through Relay.

Why it is fast: one HTTP request judges up to 150 answers, and several requests run
at once. The Haiku runner starts one CLI agent per 60-item file, which is the slow
part.

Coverage: every reported cell of every dataset (MultiHop-RAG with gpt-6-luna and
Qwen3.8, HotpotQA, Natural Questions, MuSiQue) and every question type, sampled at
random with a fixed seed. The audit never sees the Haiku verdict.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/scripts/opus_audit.py sample [--per-group 25]
  PYTHONPATH=. .venv/bin/python runs/scripts/opus_audit.py run [--workers 6]
  PYTHONPATH=. .venv/bin/python runs/scripts/opus_audit.py report
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evals.qa_metrics import normalize_answer  # noqa: E402
from evals.subagent_judge import JUDGE_GUIDE, answer_key  # noqa: E402

OUT = ROOT / "runs/audit/opus_2026-12-04"
RELAY = "http://127.0.0.1:8317/v1/messages"
MODEL = "claude-opus-5-5"
BATCH = 80

GUIDE = JUDGE_GUIDE.replace(
    "Count it\nwrong when it is a different entity, hedges between options, says it cannot\nanswer, or adds a claim that contradicts the gold answer.",
    "Count it\nwrong when it is a different entity, hedges between options, or adds a claim\nthat contradicts the gold answer. If every gold answer says the question has no\nanswer (the only gold answer is \"No answer\" or \"Insufficient information\"), then\nan answer that says the question cannot be answered from the context is correct,\nand any answer that names a specific answer is wrong.",
)

NO_ANSWER = {"no answer", "insufficient information", "insufficientinformation"}

# dataset -> {cell name: run directory or list of directories}
CELLS: dict[str, dict[str, list[str]]] = {
    "multihop_rag": {},
    "hotpotqa": {},
    "natural_questions": {},
    "musique": {},
    "multihop_rag_qwen": {},
}


def load_registry() -> None:
    final = json.loads((ROOT / "runs/final500/run_registry.json").read_text())
    for dataset, methods in final.items():
        for method, reps in methods.items():
            dirs = [d for ds in reps.values() for d in ds]
            CELLS[dataset][method] = dirs
    mechanism = json.loads((ROOT / "runs/judge_paper/runs.json").read_text())
    keep = {
        "B4_20", "B4_30", "B4_50", "B4_100", "B4_200", "AGENT_FILL100",
        "FORCED_CLOSED", "FORCED_TOP10", "B4_rev", "B4_shuf",
    }
    for name, reps in mechanism.items():
        if name in keep and not name.endswith("_infnull"):
            CELLS["multihop_rag"][name] = [d for ds in reps.values() for d in ds]
    nograph = json.loads((ROOT / "runs/nograph/run_registry.json").read_text())
    CELLS["multihop_rag"]["nograph"] = [d for ds in nograph.values() for d in ds]

    for cell, path in {
        "rag_k10": "runs/musique990/cells/rag/k10",
        "rag_k20": "runs/musique990/cells/rag/k20",
        "rag_k50": "runs/musique990/cells/rag/k50",
        "rag_k100": "runs/musique990/cells/rag/k100",
        "agent": "runs/musique990/cells/graphrag/agent",
        "nograph_flex": "runs/musique990/cells/graphrag_nograph/agent_flex",
        "raptor_k20": "runs/musique990/cells/raptor/k20",
    }.items():
        p = ROOT / path
        if (p / "results.jsonl").exists():
            CELLS["musique"][cell] = [str(p)]

    for cell in sorted((ROOT / "runs/qwen/cells/multihop_rag").glob("earlier_*")):
        CELLS["multihop_rag_qwen"][cell.name] = [str(cell)]


def rows(dirs: list[str]):
    for d in dirs:
        path = Path(d) / "results.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def sample(per_group: int) -> None:
    load_registry()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261204)
    items = []
    for dataset, cells in CELLS.items():
        for cell, dirs in cells.items():
            seen = set()
            for row in rows(dirs):
                gold = row.get("expected_answers") or []
                answer = (row.get("answer") or "").strip()
                if not answer:
                    continue
                key = answer_key(row["question"], answer)
                if key in seen:
                    continue
                seen.add(key)
                items.append(
                    {
                        "key": key,
                        "dataset": dataset,
                        "cell": cell,
                        "type": row.get("question_type") or "all",
                        "question": row["question"],
                        "gold_answers": gold,
                        "model_answer": answer,
                    }
                )
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for item in items:
        groups.setdefault((item["dataset"], item["cell"], item["type"]), []).append(item)
    picked = []
    for key, group in sorted(groups.items()):
        group.sort(key=lambda r: r["key"])
        picked.extend(rng.sample(group, min(per_group, len(group))))
    (OUT / "sample.json").write_text(json.dumps(picked, indent=1))
    print(json.dumps({"groups": len(groups), "items": len(picked), "per_group": per_group}))


def key() -> str:
    import yaml

    return yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())["access"]["api-keys"][0]


def ask(batch: list[dict], attempt: int = 1) -> list[dict]:
    body = "\n".join(
        json.dumps(
            {
                "id": item["key"],
                "question": item["question"],
                "gold_answers": item["gold_answers"],
                "model_answer": item["model_answer"],
            },
            ensure_ascii=False,
        )
        for item in batch
    )
    prompt = (
        f"{GUIDE}\n\nThe gold answer is \"No answer\" or \"Insufficient information\" when the "
        "question cannot be answered from the context. Return exactly one verdict for every item "
        "and skip none.\n\nItems, one JSON object per line:\n"
        f"{body}\n\nReturn a JSON array with one object per item: "
        '{"id": "<id>", "correct": true|false}'
    )
    response = requests.post(
        RELAY,
        headers={
            "Authorization": f"Bearer {key()}",
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "max_tokens": 8000,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=600,
    )
    response.raise_for_status()
    text = "".join(part.get("text", "") for part in response.json()["content"])
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        raise ValueError(f"no JSON array in reply: {text[:200]}")
    verdicts = json.loads(match.group(0))
    if not verdicts:
        raise ValueError("empty verdict list")
    return verdicts


def run(workers: int) -> None:
    picked = json.loads((OUT / "sample.json").read_text())
    by_key = {item["key"]: item for item in picked}
    batches = [picked[i : i + BATCH] for i in range(0, len(picked), BATCH)]
    done_dir = OUT / "verdicts"
    done_dir.mkdir(parents=True, exist_ok=True)

    def judge(items: list[dict]) -> dict[str, bool]:
        verdicts: dict[str, bool] = {}
        todo = items
        for _ in range(4):
            try:
                for row in ask(todo):
                    if row.get("id") in by_key and type(row.get("correct")) is bool:
                        verdicts[row["id"]] = row["correct"]
            except Exception as exc:  # noqa: BLE001
                print(f"retry after {repr(exc)[:120]}", flush=True)
            todo = [item for item in todo if item["key"] not in verdicts]
            if not todo:
                break
        return verdicts

    def one(index: int) -> tuple[int, int]:
        batch = batches[index]
        path = done_dir / f"batch-{index:03d}.json"
        if path.exists():
            return index, len(json.loads(path.read_text()))
        verdicts = judge(batch)
        path.write_text(json.dumps([{"id": k, "correct": v} for k, v in verdicts.items()]))
        return index, len(verdicts)

    with ThreadPoolExecutor(workers) as pool:
        for index, count in pool.map(one, range(len(batches))):
            print(f"batch {index}: {count}/{len(batches[index])}", flush=True)
    report()


def right_by_haiku(items: list[dict]) -> dict[str, bool]:
    verdicts: dict[str, bool] = {}
    paths = [p for p in glob.glob(str(ROOT / "runs/**/verdicts-answers-*.json"), recursive=True)
             if "no_answer_gold" not in p]
    for path in paths:
        try:
            rows_ = json.loads(Path(path).read_text())
        except json.JSONDecodeError:
            continue
        for row in rows_:
            if type(row.get("correct")) is bool:
                verdicts.setdefault(row["id"], row["correct"])
    for path in glob.glob(str(ROOT / "runs/answer_verdicts/no_answer_gold/answers/verdicts-answers-*.json")):
        for row in json.loads(Path(path).read_text()):
            if type(row.get("correct")) is bool:
                verdicts[row["id"]] = row["correct"]
    return {item["key"]: verdicts[item["key"]] for item in items if item["key"] in verdicts}


def kappa(rows_: list[dict]) -> float:
    n = len(rows_)
    if not n:
        return 0.0
    both = sum(1 for r in rows_ if r["haiku"] and r["opus"])
    neither = sum(1 for r in rows_ if not r["haiku"] and not r["opus"])
    po = (both + neither) / n
    ph = (both + sum(1 for r in rows_ if r["haiku"] and not r["opus"])) / n
    po_ = (both + sum(1 for r in rows_ if r["opus"] and not r["haiku"])) / n
    pe = ph * po_ + (1 - ph) * (1 - po_)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def report() -> None:
    picked = json.loads((OUT / "sample.json").read_text())
    haiku = right_by_haiku(picked)
    opus: dict[str, bool] = {}
    for path in sorted((OUT / "verdicts").glob("batch-*.json")):
        for row in json.loads(path.read_text()):
            if type(row.get("correct")) is bool:
                opus[row["id"]] = row["correct"]
    rows_ = [
        {"dataset": item["dataset"], "cell": item["cell"], "type": item["type"],
         "haiku": haiku[item["key"]], "opus": opus[item["key"]]}
        for item in picked
        if item["key"] in haiku and item["key"] in opus
    ]
    lines = ["# Opus audit of the judged answers", "",
             f"Sampled {len(picked)} answers, audited {len(rows_)}.", ""]
    lines.append(f"Agreement: {100 * sum(1 for r in rows_ if r['haiku'] == r['opus']) / len(rows_):.1f}% "
                 f"(kappa {kappa(rows_):.3f})")
    lines.append("")
    lines.append("| Dataset | n | Haiku right | Opus right | Haiku said right, Opus wrong | Haiku said wrong, Opus right |")
    lines.append("|---|---|---|---|---|---|")
    for dataset in sorted({r["dataset"] for r in rows_}):
        part = [r for r in rows_ if r["dataset"] == dataset]
        fp = sum(1 for r in part if r["haiku"] and not r["opus"])
        fn = sum(1 for r in part if r["opus"] and not r["haiku"])
        lines.append(
            f"| {dataset} | {len(part)} | {100 * mean(r['haiku'] for r in part):.1f} | "
            f"{100 * mean(r['opus'] for r in part):.1f} | {fp} | {fn} |"
        )
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "sample":
        sample(int(sys.argv[sys.argv.index("--per-group") + 1]) if "--per-group" in sys.argv else 25)
    elif command == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6)
    elif command == "report":
        report()
    else:
        raise SystemExit("give sample, run or report")
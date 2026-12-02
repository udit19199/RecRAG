"""Drive slice 4 end to end.

Usage (repo root): PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/drive_slice4.py all

The driver keeps at most three question processes or answer workers in flight,
writes runs/fresh500/status/slice4.md, and stops before the full cells if the
five-question Relay-high reasoning check fails.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from slice4_common import FRESH, prepare_relay_high, write_slice_status  # noqa: E402
from slice4_graphoff import cell_dir, verify as verify_graphoff, work_dir  # noqa: E402
from slice4_k20 import verify as verify_k20  # noqa: E402

PY = ROOT / ".venv/bin/python"
SCRIPTS = ROOT / "runs/fresh500/scripts"
LOGS = FRESH / "work/slice4/logs"
SHARDS = 3


def lines(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


def command(args: list[str]) -> list[str]:
    return [str(PY), str(SCRIPTS / args[0]), *args[1:]]


def log_tail(path: Path) -> str:
    return "\n".join(path.read_text(errors="replace").splitlines()[-8:])[:1000] if path.exists() else ""


def wait_one(process: subprocess.Popen, log: Path, label: str, progress_fn) -> None:
    while process.poll() is None:
        write_slice_status("running", progress_fn())
        time.sleep(60)
    if process.returncode:
        raise RuntimeError(f"{label} failed with exit {process.returncode}: {log_tail(log)}")


def run_one(args: list[str], label: str, progress_fn) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{label}.log"
    write_slice_status("running", progress_fn())
    with log.open("a") as output:
        process = subprocess.Popen(command(args), cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "."})
    write_slice_status("running", f"{progress_fn()} (pid {process.pid})")
    wait_one(process, log, label, progress_fn)


def run_parallel(items: list[tuple[list[str], str]], label: str, progress_fn) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    processes = []
    for args, name in items:
        log = LOGS / f"{label}-{name}.log"
        with log.open("a") as output:
            process = subprocess.Popen(command(args), cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "."})
        processes.append((process, log, name))
    write_slice_status("running", f"{progress_fn()}; pids {', '.join(str(p.pid) for p, _, _ in processes)}")
    while any(process.poll() is None for process, _, _ in processes):
        write_slice_status("running", progress_fn())
        time.sleep(60)
    failed = [(process, log, name) for process, log, name in processes if process.returncode]
    if failed:
        process, log, name = failed[0]
        raise RuntimeError(f"{label}/{name} failed with exit {process.returncode}: {log_tail(log)}")


def graphoff_progress(cell: str, total: int):
    def progress() -> str:
        counts = [lines(work_dir(cell, shard, SHARDS) / "retrieval.jsonl") for shard in range(SHARDS)]
        return f"graph-off {cell} retrieval {'+'.join(map(str, counts))} = {sum(counts)}/{total}"

    return progress


def cell_answer_progress(cell: str, total: int):
    def progress() -> str:
        return f"graph-off {cell} answering: {lines(cell_dir(cell) / 'results.jsonl')}/{total} result rows"

    return progress


def k20_progress() -> str:
    parts = []
    for method in ("rag", "graphrag", "raptor", "hipporag"):
        path = FRESH / "cells/multihop_rag_earlier" / method / "k20/results.jsonl"
        parts.append(f"{method} {lines(path)}/500")
    return "K=20 re-answers: " + ", ".join(parts)


def embedding_credit_available() -> bool:
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env", override=True)
    try:
        OpenAI(timeout=30, max_retries=0).embeddings.create(
            input="embedding availability check",
            model="text-embedding-3-small",
            dimensions=1536,
        )
        return True
    except Exception as exc:  # noqa: BLE001 - only the named credit failure is a planned skip
        if "credit_balance_exhausted" in str(exc):
            return False
        raise


def reasoning_report(smoke: Path) -> dict:
    prepare_relay_high()
    import benchmark

    benchmark.answer_saved(smoke / "retrieval.jsonl")
    results = [json.loads(line) for line in (smoke / "results.jsonl").read_text().splitlines() if line.strip()]
    reasoning = []
    for row in results:
        calls = (row.get("question_cost") or {}).get("calls", [])
        if row.get("answer") and calls and calls[-1].get("kind") == "responses":
            reasoning.append(calls[-1].get("reasoning_tokens", 0))
    report = {
        "answers": len(results),
        "reasoning_tokens": reasoning,
        "median": median(reasoning) if reasoning else 0,
        "zero": sum(value == 0 for value in reasoning),
        "zero_share": (sum(value == 0 for value in reasoning) / len(reasoning)) if reasoning else 1,
        "passed": bool(reasoning) and median(reasoning) > 0 and sum(value == 0 for value in reasoning) / len(reasoning) < 0.1,
    }
    (FRESH / "status/slice4_reasoning_check.json").write_text(json.dumps(report, indent=1))
    if not report["passed"]:
        write_slice_status("failed", "Relay-high reasoning precheck failed", json.dumps(report))
        raise RuntimeError(f"Relay-high reasoning precheck failed: {report}")
    write_slice_status("running", f"reasoning precheck passed: median {report['median']}, zero {report['zero']}/{len(reasoning)}")
    return report


def answer_only_precheck() -> dict:
    """Five-answer Relay-high check when live retrieval is embedding-blocked."""
    source = ROOT / "runs/budget_ladder/cells/multihop_rag/rag/k20"
    smoke = FRESH / "work/slice4/reasoning-precheck-answer-only"
    smoke.mkdir(parents=True, exist_ok=True)
    rows = (source / "retrieval.jsonl").read_text().splitlines()[:5]
    (smoke / "retrieval.jsonl").write_text("".join(line + "\n" for line in rows))
    settings = json.loads((source / "settings.json").read_text())
    settings["llm"]["reasoning_effort"] = "high"
    (smoke / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    return reasoning_report(smoke)


def graphoff_precheck() -> dict:
    write_slice_status("running", "reasoning precheck: graph-off retrieval for 5 questions")
    tasks = [
        (["slice4_graphoff.py", "retrieve", "new500", "0", "3", "3"], "s0"),
        (["slice4_graphoff.py", "retrieve", "new500", "1", "3", "1"], "s1"),
        (["slice4_graphoff.py", "retrieve", "new500", "2", "3", "1"], "s2"),
    ]

    def smoke_progress() -> str:
        counts = [
            lines(work_dir("new500", 0, 3, 3) / "retrieval.jsonl"),
            lines(work_dir("new500", 1, 3, 1) / "retrieval.jsonl"),
            lines(work_dir("new500", 2, 3, 1) / "retrieval.jsonl"),
        ]
        return f"reasoning precheck retrieval {sum(counts)}/5"

    run_parallel(tasks, "precheck", smoke_progress)
    smoke = FRESH / "work/slice4/reasoning-precheck"
    smoke.mkdir(parents=True, exist_ok=True)
    inputs = [
        work_dir("new500", 0, 3, 3),
        work_dir("new500", 1, 3, 1),
        work_dir("new500", 2, 3, 1),
    ]
    rows = []
    for path in inputs:
        rows.extend((path / "retrieval.jsonl").read_text().splitlines())
    rows = [line for line in rows if line.strip()]
    if len(rows) != 5:
        raise RuntimeError(f"precheck has {len(rows)} retrieval rows, expected 5")
    (smoke / "retrieval.jsonl").write_text("".join(line + "\n" for line in rows))
    (smoke / "settings.json").write_text((inputs[0] / "settings.json").read_text())
    return reasoning_report(smoke)


def precheck() -> tuple[dict, str]:
    if embedding_credit_available():
        return graphoff_precheck(), "ready"
    write_slice_status(
        "running",
        "direct OpenAI embedding credits exhausted; graph-off retrieval is blocked, checking Relay answers on saved retrieval rows",
    )
    return answer_only_precheck(), "embedding-credits-exhausted"


def graphoff_cell(cell: str, total: int) -> None:
    tasks = [
        (["slice4_graphoff.py", "retrieve", cell, str(shard), str(SHARDS)], f"s{shard}")
        for shard in range(SHARDS)
    ]
    run_parallel(tasks, f"graphoff-{cell}", graphoff_progress(cell, total))
    run_one(
        ["slice4_graphoff.py", "merge", cell, str(SHARDS)],
        f"graphoff-{cell}-merge",
        lambda: f"graph-off {cell}: merging shards",
    )
    run_one(
        ["slice4_graphoff.py", "answer", cell],
        f"graphoff-{cell}-answer",
        cell_answer_progress(cell, total),
    )
    run_one(
        ["slice4_graphoff.py", "verify", cell],
        f"graphoff-{cell}-verify",
        lambda: f"graph-off {cell}: verifying",
    )


def all_work() -> None:
    write_slice_status("running", "starting slice 4")
    _, mode = precheck()
    graphoff_blocked = mode == "embedding-credits-exhausted"
    if graphoff_blocked:
        (FRESH / "status/slice4_graphoff_blocked.json").write_text(json.dumps({
            "blocked": "credit_balance_exhausted",
            "detail": "The no-graph agent needs a new query embedding for every vector_search call. The direct OpenAI embedding key is out of credits, and Relay has no /v1/embeddings route (404).",
            "unblock": "Restore OpenAI embedding credits, then rerun drive_slice4.py all; retrieval shards resume from saved rows.",
        }, indent=1))
    else:
        graphoff_cell("new500", 500)
        graphoff_cell("earlier250", 250)
    run_one(["slice4_k20.py", "copy"], "k20-copy", lambda: "copying the four earlier K=20 cells")
    env = dict(os.environ)
    env["PYTHONPATH"] = "."
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / "k20-answer.log"
    with log.open("a") as output:
        process = subprocess.Popen(command(["slice4_k20.py", "answer"]), cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, env=env)
    wait_one(process, log, "k20-answer", k20_progress)
    k20_report = verify_k20()
    if graphoff_blocked:
        final = {
            "graphoff": "blocked: direct OpenAI embedding credits exhausted; Relay has no embeddings route",
            "k20": k20_report,
            "complete": False,
        }
        (FRESH / "status/slice4_final.json").write_text(json.dumps(final, indent=1))
        write_slice_status("failed", "four K=20 cells finished; graph-off cells blocked by embedding credits", "credit_balance_exhausted")
        raise SystemExit(1)
    graph_reports = {
        cell: json.loads((cell_dir(cell) / "slice4_verify.json").read_text())
        for cell in ("new500", "earlier250")
    }
    final = {
        "graphoff": graph_reports,
        "k20": k20_report,
        "complete": all(report["complete"] for report in graph_reports.values()) and k20_report["complete"],
    }
    (FRESH / "status/slice4_final.json").write_text(json.dumps(final, indent=1))
    if not final["complete"]:
        write_slice_status("failed", "verification incomplete", json.dumps(final)[:800])
        raise SystemExit(1)
    write_slice_status("done", "slice 4 complete: graph-off new500 and earlier250; four K=20 cells re-answered")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] != "all":
        raise SystemExit("usage: drive_slice4.py all")
    try:
        all_work()
    except Exception as exc:  # noqa: BLE001 - status must name the failure
        write_slice_status("failed", "slice 4 driver stopped", repr(exc)[:500])
        raise


if __name__ == "__main__":
    main()

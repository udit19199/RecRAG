"""Slice 4: re-answer the earlier MultiHop-RAG K=20 cells at Relay high.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_k20.py copy
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_k20.py answer
  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/slice4_k20.py verify
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from slice4_common import FRESH, prepare_relay_high, write_slice_status  # noqa: E402

DATASET = "multihop_rag"
OUT_DATASET = "multihop_rag_earlier"
METHODS = ["rag", "graphrag", "raptor", "hipporag"]
SOURCE = ROOT / "runs/budget_ladder/cells" / DATASET


def out_dir(method: str) -> Path:
    return FRESH / "cells" / OUT_DATASET / method / "k20"


def copy_cells() -> None:
    for method in METHODS:
        source = SOURCE / method / "k20"
        out = out_dir(method)
        out.mkdir(parents=True, exist_ok=True)
        retrieval_source = source / "retrieval.jsonl"
        retrieval_out = out / "retrieval.jsonl"
        if retrieval_out.exists() and retrieval_out.read_bytes() != retrieval_source.read_bytes():
            raise SystemExit(f"{retrieval_out} differs from its source; refusing to overwrite")
        shutil.copyfile(retrieval_source, retrieval_out)
        settings = json.loads((source / "settings.json").read_text())
        settings["llm"]["reasoning_effort"] = "high"
        settings_text = json.dumps(settings, indent=2) + "\n"
        settings_out = out / "settings.json"
        if settings_out.exists() and settings_out.read_text() != settings_text:
            raise SystemExit(f"{settings_out} differs; refusing to overwrite")
        settings_out.write_text(settings_text)
        rows = sum(1 for line in retrieval_source.read_text().splitlines() if line.strip())
        print(f"copied {method}/k20: {rows} rows", flush=True)


def progress(path: Path) -> tuple[int, int, int]:
    retrieval = [json.loads(line) for line in (path / "retrieval.jsonl").read_text().splitlines() if line.strip()]
    upstream_failed = {row["record_id"] for row in retrieval if row.get("retrieval_error")}
    result_path = path / "results.jsonl"
    results = [
        json.loads(line)
        for line in (result_path.read_text().splitlines() if result_path.exists() else [])
        if line.strip()
    ]
    expected = {row["record_id"] for row in retrieval}
    results = [row for row in results if row["record_id"] in expected]
    processed = {row["record_id"] for row in results if row.get("answer") or row["record_id"] in upstream_failed}
    failures = [row for row in results if not row.get("answer") and row["record_id"] not in upstream_failed]
    return len(processed), len(retrieval), len(failures)


def answer_cells() -> None:
    prepare_relay_high()
    import benchmark

    for method in METHODS:
        path = out_dir(method)
        attempts = 0
        while True:
            benchmark.answer_saved(path / "retrieval.jsonl")
            answered, total, failures = progress(path)
            print(f"{method}/k20: {answered}/{total} processed, {failures} answer failures", flush=True)
            if answered == total:
                break
            attempts += 1
            if attempts >= 2:
                raise RuntimeError(f"{method}/k20 stayed incomplete after one retry: {answered}/{total}")
            print(f"{method}/k20: retrying incomplete answers once after 60s", flush=True)
            time.sleep(60)


def verify() -> dict:
    report = {}
    ok = True
    for method in METHODS:
        path = out_dir(method)
        answered, total, failures = progress(path)
        reasoning = []
        for line in (path / "results.jsonl").read_text().splitlines() if (path / "results.jsonl").exists() else []:
            row = json.loads(line)
            calls = (row.get("question_cost") or {}).get("calls", [])
            if row.get("answer") and calls and calls[-1].get("kind") == "responses":
                reasoning.append(calls[-1].get("reasoning_tokens", 0))
        item = {
            "answered": answered,
            "total": total,
            "answer_failures": failures,
            "settings_reasoning": json.loads((path / "settings.json").read_text())["llm"]["reasoning_effort"],
            "answer_reasoning_median": median(reasoning) if reasoning else None,
            "answer_reasoning_zero": sum(value == 0 for value in reasoning),
            "answer_reasoning_count": len(reasoning),
        }
        item["complete"] = answered == total == 500 and item["settings_reasoning"] == "high"
        ok = ok and item["complete"]
        report[method] = item
    out = {"cells": report, "complete": ok}
    (FRESH / "status" / "slice4_k20_verify.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    command = sys.argv[1]
    try:
        if command == "copy":
            copy_cells()
        elif command == "answer":
            answer_cells()
        elif command == "verify":
            verify()
        else:
            raise SystemExit(f"unknown command {command}")
    except Exception as exc:  # noqa: BLE001 - status must name the failure
        write_slice_status("failed", f"slice4 k20 {command}", repr(exc)[:400])
        raise


if __name__ == "__main__":
    main()

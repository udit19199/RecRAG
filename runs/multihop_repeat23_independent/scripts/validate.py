"""Validate the independent MultiHop-RAG repeat run and write validation.json.

Usage (repo root): .venv/bin/python runs/multihop_repeat23_independent/scripts/validate.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))

from common import INFNULL, RUN, answer_cells, cell, questions, shard_prefix, work  # noqa: E402

INVALID = ROOT / "runs/multihop_repeat23"
FINAL500 = json.loads((ROOT / "runs/final500/run_registry.json").read_text())


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loc(text: str) -> Path:
    return ROOT / text[text.index("runs/"):]


def r1_retrieval(half: str, method: str, k: int) -> list[Path]:
    if half == "new500":
        return [ROOT / f"runs/fresh500/cells/multihop_rag/{method}/k{k}/retrieval.jsonl"]
    return [ROOT / f"runs/budget_ladder/cells/multihop_rag/{method}/k{k}/retrieval.jsonl"]


def shard_keys(folder: Path, pattern: str) -> set[tuple[str, str]]:
    keys = set()
    for path in folder.glob(f"{pattern}/retrieval.jsonl"):
        for row in read(path):
            if not row.get("retrieval_error"):
                keys.add((row["record_id"], row["started_at"]))
    return keys


def main() -> None:
    new, old = questions()
    types = {}
    for path in [ROOT / "runs/fresh500/cells/multihop_rag/rag/k10/retrieval.jsonl",
                 ROOT / "runs/budget_ladder/cells/multihop_rag/rag/k100/retrieval.jsonl"]:
        for row in read(path):
            types[row["record_id"]] = row["question_type"]
    report = {"cells": [], "problems": []}

    def problem(text: str) -> None:
        report["problems"].append(text)

    retrieval_rows = {}
    for path in answer_cells():
        half, method, k, rep = path.parts[-4], path.parts[-3], int(path.parts[-2][1:]), int(path.name[1:])
        ids = [f"multihop-rag-{i}" for i in (new if half == "new500" else old)]
        subset = "infnull" if half == "earlier500" and method in {"rag", "graphrag"} else "all"
        if subset == "infnull":
            ids = [i for i in ids if types[i] in INFNULL]
        name = str(path.relative_to(ROOT))
        settings = json.loads((path / "settings.json").read_text())
        retrieval = read(path / "retrieval.jsonl")
        results = read(path / "results.jsonl")
        retrieval_rows[(half, method, k, rep)] = {r["record_id"]: r for r in retrieval}
        stat = (path / "retrieval.jsonl").stat()
        entry = {
            "cell": name,
            "expected_rows": len(ids),
            "retrieval_rows": len(retrieval),
            "results_rows": len(results),
            "unique_retrieval_ids": len({r["record_id"] for r in retrieval}),
            "unique_result_ids": len({r["record_id"] for r in results}),
            "ids_match_design": sorted(r["record_id"] for r in results) == sorted(ids)
            and sorted(r["record_id"] for r in retrieval) == sorted(ids),
            "retrieval_errors": sum(bool(r.get("retrieval_error")) for r in retrieval),
            "empty_answers": sum(not (r.get("answer") or "").strip() for r in results),
            "reasoning_effort": settings["llm"]["reasoning_effort"],
            "answer_model": settings["llm"]["model"],
            "top_k_setting": settings["retrieval"]["top_k"],
            "passages_per_row_min": min(len(r["retrieval"]["passages"]) for r in retrieval),
            "passages_per_row_max": max(len(r["retrieval"]["passages"]) for r in retrieval),
            "retrieval_hardlinks": stat.st_nlink,
            "types": {t: sum(types[r["record_id"]] == t for r in results) for t in sorted({types[i] for i in ids})},
        }
        if not entry["ids_match_design"] or entry["retrieval_rows"] != len(ids) or entry["results_rows"] != len(ids):
            problem(f"{name}: rows do not match the design")
        if entry["unique_retrieval_ids"] != len(retrieval) or entry["unique_result_ids"] != len(results):
            problem(f"{name}: duplicate record ids")
        if entry["retrieval_errors"] or entry["empty_answers"]:
            problem(f"{name}: retrieval errors or empty answers")
        if entry["reasoning_effort"] != "medium" or entry["answer_model"] != "gpt-6-luna" or entry["top_k_setting"] != k:
            problem(f"{name}: settings differ from SPEC")
        if entry["passages_per_row_min"] != k or entry["passages_per_row_max"] != k:
            problem(f"{name}: rows do not all hold {k} passages")
        if stat.st_nlink != 1:
            problem(f"{name}: retrieval.jsonl is a hard link")
        sha = digest(path / "retrieval.jsonl")
        entry["retrieval_sha256"] = sha
        for r1 in r1_retrieval(half, method, k):
            if r1.exists():
                entry["same_bytes_as_r1"] = digest(r1) == sha
                entry["same_inode_as_r1"] = r1.stat().st_ino == stat.st_ino
                r1_keys = {(r["record_id"], r["started_at"]) for r in read(r1)}
                entry["rows_copied_from_r1"] = sum((r["record_id"], r["started_at"]) in r1_keys for r in retrieval)
                if entry["same_bytes_as_r1"] or entry["same_inode_as_r1"] or entry["rows_copied_from_r1"]:
                    problem(f"{name}: retrieval copied from repeat 1")
        bad = INVALID / half / method / f"k{k}" / f"r{rep}" / "retrieval.jsonl"
        if bad.exists():
            bad_keys = {(r["record_id"], r["started_at"]) for r in read(bad)}
            entry["rows_shared_with_invalid_run"] = sum((r["record_id"], r["started_at"]) in bad_keys for r in retrieval)
            entry["same_inode_as_invalid_run"] = bad.stat().st_ino == stat.st_ino
            if entry["rows_shared_with_invalid_run"] or entry["same_inode_as_invalid_run"]:
                problem(f"{name}: shares rows with runs/multihop_repeat23")
        if method != "graphrag" or k == 10:
            folder = work(half, method, k, rep, subset)
            used = shard_keys(folder, f"{shard_prefix(method, k)}-*")
            other = shard_keys(folder, "*shard-*") - used
            keys = {(r["record_id"], r["started_at"]) for r in retrieval}
            entry["shards_used"] = f"{shard_prefix(method, k)}-*"
            entry["rows_from_used_shards"] = len(keys & used)
            entry["rows_from_other_shards"] = len(keys & other)
            if keys - used or keys & other:
                problem(f"{name}: rows not from {shard_prefix(method, k)} shards")
        report["cells"].append(entry)

    fills = []
    for half in ["new500", "earlier500"]:
        for rep in [2, 3]:
            fill = retrieval_rows[(half, "graphrag", 100, rep)]
            normal = retrieval_rows[(half, "rag", 100, rep)]
            if half == "new500":
                agent = retrieval_rows[(half, "graphrag", 10, rep)]
                agent_source = str(cell(half, "graphrag", 10, rep).relative_to(ROOT))
            else:
                agent = {}
                for part in FINAL500["multihop_rag"]["graphrag"][str(rep)]:
                    agent.update({r["record_id"]: r for r in read(loc(part) / "retrieval.jsonl")})
                agent_source = f"runs/final500/run_registry.json graphrag repeat {rep}"
            ok = 0
            for rid, row in fill.items():
                picks = agent[rid]["retrieval"]["passages"]
                passages = row["retrieval"]["passages"]
                expected = list(picks)
                for p in normal[rid]["retrieval"]["passages"]:
                    if len(expected) >= 100:
                        break
                    if p not in expected:
                        expected.append(p)
                if passages == expected and row["retrieval"]["trace"] == [{"tool": "agent_independent_then_top100_fill"}] \
                        and row["started_at"] == agent[rid]["started_at"]:
                    ok += 1
            entry = {"cell": str(cell(half, "graphrag", 100, rep).relative_to(ROOT)), "agent_picks_from": agent_source,
                     "fill_from": str(cell(half, "rag", 100, rep).relative_to(ROOT)), "rows": len(fill),
                     "rows_match_picks_then_same_repeat_top100": ok}
            if ok != len(fill):
                problem(f"{entry['cell']}: {len(fill) - ok} rows do not match picks + same-repeat fill")
            fills.append(entry)
    report["agent_fill100_provenance"] = fills

    independence = []
    for (half, method, k, rep), rows in retrieval_rows.items():
        if rep != 2 or (method == "graphrag" and k == 100):
            continue
        other = retrieval_rows[(half, method, k, 3)]
        same_list = sum(rows[i]["retrieval"]["passages"] == other[i]["retrieval"]["passages"] for i in rows)
        same_start = sum(rows[i]["started_at"] == other[i]["started_at"] for i in rows)
        independence.append({"cells": f"{half}/{method}/k{k} r2 vs r3", "rows": len(rows),
                             "same_started_at": same_start, "same_passage_list": same_list})
        if same_start:
            problem(f"{half}/{method}/k{k}: r2 and r3 share {same_start} retrieval timestamps")
    report["r2_vs_r3_independence"] = independence
    report["totals"] = {
        "cells": len(report["cells"]),
        "retrieval_rows_searched": sum(c["retrieval_rows"] for c in report["cells"] if not c["cell"].endswith(("graphrag/k100/r2", "graphrag/k100/r3"))),
        "answer_rows": sum(c["results_rows"] for c in report["cells"]),
        "empty_answers": sum(c["empty_answers"] for c in report["cells"]),
        "retrieval_errors": sum(c["retrieval_errors"] for c in report["cells"]),
    }
    report["repairs"] = [
        "RAPTOR at 100, repeats 2-3 (4 cells): the first retrieval left RECRAG_RAPTOR_TOKEN_CAP at its 3,500-token "
        "default and kept 14-23 items per question. Retrieved again with the cap off (medium-uncapped-shard-*), "
        "answered and judged again. The capped answers stay on disk, not in git: work/*-raptor-k100-r*-all/capped-answers."
    ]
    report["ok"] = not report["problems"]
    (RUN / "validation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"ok": report["ok"], "totals": report["totals"], "problems": report["problems"][:20]}, indent=1))
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()

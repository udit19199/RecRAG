from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "runs/multihop_repeat23_independent"
INFNULL = {"inference_query", "null_query"}
METHODS = ["rag", "graphrag", "raptor", "hipporag"]


def questions() -> tuple[list[int], list[int]]:
    new = json.loads((ROOT / "runs/fresh500/questions.json").read_text())["multihop_rag"]["new500"]
    old = json.loads((ROOT / "runs/final500/questions.json").read_text())["multihop_rag"]["all500"]
    return new, old


def cell(half: str, method: str, k: int, rep: int) -> Path:
    return RUN / half / method / f"k{k}" / f"r{rep}"


def work(half: str, method: str, k: int, rep: int, subset: str) -> Path:
    return RUN / "work" / f"{half}-{method}-k{k}-r{rep}-{subset}"


def shard_prefix(method: str, k: int) -> str:
    return "medium-uncapped-shard" if method == "raptor" and k == 100 else "medium-shard"


def retrieval_jobs() -> list[dict]:
    jobs = []
    for method in ["rag", "raptor", "hipporag"]:
        for k in [100, 10]:
            for rep in [2, 3]:
                jobs.append({"half": "new500", "method": method, "k": k, "rep": rep, "subset": "all"})
    for rep in [2, 3]:
        jobs.append({"half": "new500", "method": "graphrag", "k": 10, "rep": rep, "subset": "all"})
        jobs.append({"half": "earlier500", "method": "rag", "k": 100, "rep": rep, "subset": "infnull"})
        for method in ["raptor", "hipporag"]:
            jobs.append({"half": "earlier500", "method": method, "k": 100, "rep": rep, "subset": "all"})
    return jobs


def answer_cells() -> list[Path]:
    cells = []
    for k in [100, 10]:
        for rep in [2, 3]:
            for method in METHODS:
                cells.append(cell("new500", method, k, rep))
    for rep in [2, 3]:
        for method in METHODS:
            cells.append(cell("earlier500", method, 100, rep))
    return cells

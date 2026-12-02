"""Answered rows per cell for every run still open (fresh500, MuSiQue, Qwen), plus judge and slice status lines.

PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/progress.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def answered(path: Path) -> int:
    if not path.exists():
        return 0
    return len({json.loads(line)["record_id"] for line in path.read_text().splitlines() if line.strip()})


def retrieved(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


roots = [ROOT / "runs/fresh500/cells", ROOT / "runs/qwen/cells", *sorted((ROOT / "runs").glob("musique*/cells"))]
for root in roots:
    if not root.exists():
        print(f"{root.relative_to(ROOT)}: no cells yet")
        continue
    print(f"## {root.relative_to(ROOT)}")
    for cell in sorted({p.parent for p in root.rglob("retrieval.jsonl")} | {p.parent for p in root.rglob("results.jsonl")}):
        if "multihop_rag_earlier" in cell.parts:
            continue
        print(f"{cell.relative_to(root)}: answered {answered(cell / 'results.jsonl')}, retrieved {retrieved(cell / 'retrieval.jsonl')}")
print("## status")
for status in sorted([*(ROOT / "runs/fresh500/status").glob("*.md"), *(ROOT / "runs").glob("musique*/STATUS.md"), ROOT / "runs/qwen/STATUS.md"]):
    if status.exists():
        lines = [line for line in status.read_text().splitlines() if line.startswith(("stage:", "progress:", "last error:", "needs lead:"))]
        print(f"{status.relative_to(ROOT)}: " + " | ".join(line[:200] for line in lines))

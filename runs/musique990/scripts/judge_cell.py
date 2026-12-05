"""Export MuSiQue gold-fact judge work for completed answer cells."""

import fcntl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

from judge_export_fresh import export_facts  # noqa: E402

MUSIQUE = ROOT / "runs/musique990"
CELLS = [
    MUSIQUE / "cells/rag/k10",
    MUSIQUE / "cells/rag/k20",
    MUSIQUE / "cells/rag/k50",
    MUSIQUE / "cells/rag/k100",
    MUSIQUE / "cells/graphrag/agent",
    MUSIQUE / "cells/graphrag_nograph/agent",
    MUSIQUE / "cells/graphrag_nograph/agent_flex",
    MUSIQUE / "cells/raptor/k20",
    MUSIQUE / "cells/raptor/k100",
    MUSIQUE / "cells/hipporag/k20",
    MUSIQUE / "cells/hipporag/k100",
    MUSIQUE / "cells/graphrag/agent_fill100",
]


def rows(path: Path):
    if not path.exists():
        return []
    return [line for line in path.read_text().splitlines() if line.strip()]


def complete(cell: Path) -> bool:
    return len(rows(cell / "retrieval.jsonl")) == 990 and len(rows(cell / "results.jsonl")) == 990


def main() -> None:
    lock_path = MUSIQUE / "judge/export.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cells = [cell for cell in CELLS if complete(cell)]
        print("complete cells", len(cells), [str(cell.relative_to(ROOT)) for cell in cells])
        export_facts(cells)


if __name__ == "__main__":
    main()

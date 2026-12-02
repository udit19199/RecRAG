"""Freeze 500 fresh MultiHop-RAG questions, 125 per type (2 Dec 2026).

Run from the repo root, before any of these questions runs:
PYTHONPATH=. uv run python runs/fresh500/scripts/select_questions.py

Reviewer item "fresh, untouched test set". A question is excluded when its id
appears in any file under runs/ (every questions.json, run, tuning run and judge
file) or in the final500 set. The 500 are drawn with seed 20261202; together
with the 500 final500 MultiHop-RAG questions they make 250 per type, 1000 total.
"""

import collections
import glob
import json
import random
import re
from pathlib import Path

from dataset import _multihop_queries, load_multihop_rag_record

OUT = Path("runs/fresh500")
SEED = 20261202
PER_TYPE = 125

final500 = json.loads(Path("runs/final500/questions.json").read_text())["multihop_rag"]
used: set[int] = set(final500["all500"])
in_question_files: set[int] = set()
scanned = 0
for path in glob.glob("runs/**/*", recursive=True):
    if not path.endswith((".json", ".jsonl", ".md", ".log")) or path.startswith(
        ("runs/hf-cache", str(OUT))
    ):
        continue
    try:
        text = Path(path).read_text(errors="ignore")
    except (IsADirectoryError, OSError):
        continue
    scanned += 1
    found = {int(m) for m in re.findall(r"multihop-rag-(\d+)", text)}
    used |= found
    if path.endswith("questions.json"):
        in_question_files |= found
in_question_files |= set(final500["all500"])

by_type: dict[str, list[int]] = collections.defaultdict(list)
for index in range(len(_multihop_queries())):
    if index not in used:
        by_type[load_multihop_rag_record(index).question_type].append(index)
rnd = random.Random(SEED)
new = {kind: sorted(rnd.sample(pool, PER_TYPE)) for kind, pool in sorted(by_type.items())}
order = [index for group in zip(*new.values()) for index in group]
assert len(set(order)) == 4 * PER_TYPE
assert not set(order) & used and not set(order) & in_question_files

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "questions.json").write_text(
    json.dumps(
        {
            "multihop_rag": {
                "seed": SEED,
                "files_scanned": scanned,
                "excluded_used": len(used),
                "available": {kind: len(pool) for kind, pool in sorted(by_type.items())},
                "new500_by_type": new,
                "new500": order,
                "with_final500": final500["all500"] + order,
            }
        },
        indent=1,
    )
)
print(
    "excluded",
    len(used),
    "available",
    {kind: len(pool) for kind, pool in sorted(by_type.items())},
    "| drawn",
    len(order),
)

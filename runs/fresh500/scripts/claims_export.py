"""Export the fresh500 claims stage for the Claude Haiku gold-fact judge.

Same prompt, batch size and export shape as runs/final500/scripts/judge_claims.py,
for the 375 non-null questions in runs/fresh500/questions.json.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dataset import load_multihop_rag_record  # noqa: E402
from evals.haiku_fact_judge import CLAIMS_GUIDE, ClaimsTask, _write_batches  # noqa: E402

OUT = ROOT / "runs/fresh500/judge"

questions = json.loads((ROOT / "runs/fresh500/questions.json").read_text())["multihop_rag"]
tasks = []
counts = {}
for kind, indices in sorted(questions["new500_by_type"].items()):
    with_gold = 0
    for index in indices:
        record = load_multihop_rag_record(index)
        sentences = list(record.supporting_sentences())
        if sentences:
            tasks.append(ClaimsTask(id=record.id, sentences=sentences))
            with_gold += 1
    counts[kind] = {"with_gold": with_gold, "questions": len(indices)}
assert len(tasks) == 375
assert len({task.id for task in tasks}) == len(tasks)
random.Random(20261113).shuffle(tasks)
_write_batches(OUT / "claims", CLAIMS_GUIDE, tasks, 10)
(OUT / "claims_questions.json").write_text(json.dumps(counts, indent=1))
print(counts, len(tasks), "questions")

"""Export the MuSiQue claims stage for the Claude Haiku gold-fact judge.

Same prompt, batch size and export shape as fresh500: ten questions per file.

  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/claims_export.py
"""

import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

os.environ.setdefault(
    "RECRAG_MUSIQUE_ROWS", str(ROOT / "runs/musique990/questions_rows.json")
)

from dataset import load_musique_record  # noqa: E402
from evals.haiku_fact_judge import CLAIMS_GUIDE, ClaimsTask, _write_batches  # noqa: E402

OUT = ROOT / "runs/musique990/judge"

rows = json.loads((ROOT / "runs/musique990/questions_rows.json").read_text())
tasks = []
for index in range(len(rows)):
    record = load_musique_record(index)
    sentences = list(record.supporting_sentences())
    if sentences:
        tasks.append(ClaimsTask(id=record.id, sentences=sentences))
assert len({task.id for task in tasks}) == len(tasks)
random.Random(20261113).shuffle(tasks)
_write_batches(OUT / "claims", CLAIMS_GUIDE, tasks, 10)
print(len(tasks), "questions with gold sentences")

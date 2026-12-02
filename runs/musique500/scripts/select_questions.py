"""Freeze the MuSiQue 500-question set.

Run from the repo root:
PYTHONPATH=. uv run python runs/musique500/scripts/select_questions.py
"""

import collections
import json
import random
import subprocess
from hashlib import sha256
from pathlib import Path

OUT = Path("runs/musique500")
UPSTREAM = Path("musique-upstream")
ROWS_SOURCE = UPSTREAM / "musique_ans_v1.0_dev.jsonl"
SEED = 42
COUNT = 500

rows = [json.loads(line) for line in ROWS_SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
if len(rows) != 2417:
    raise SystemExit(f"MuSiQue-Ans dev has {len(rows)} rows, expected 2417")
indices = sorted(random.Random(SEED).sample(range(len(rows)), COUNT))
picked = [rows[index] for index in indices]
rows_path = OUT / "questions_rows.json"
rows_path.parent.mkdir(parents=True, exist_ok=True)
rows_path.write_text(json.dumps(picked, ensure_ascii=False), encoding="utf-8")
commit = subprocess.run(
    ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
    check=True,
    capture_output=True,
    text=True,
).stdout.strip()
hop_by_id = {row["id"]: row["id"].split("__", 1)[0] for row in picked}
hop_counts = collections.Counter(hop_by_id.values())
questions = {
    "source": "musique-upstream/musique_ans_v1.0_dev.jsonl (clone of Hugging Face dataset repo bdsaglam/musique; MuSiQue-Ans dev)",
    "commit": commit,
    "sha256": sha256(ROWS_SOURCE.read_bytes()).hexdigest(),
    "seed": SEED,
    "sample": f"random.Random({SEED}).sample(range(2417), {COUNT}), sorted",
    "indices": indices,
    "ids": [row["id"] for row in picked],
    "hop_by_id": hop_by_id,
    "hop_counts": {key: hop_counts[key] for key in sorted(hop_counts)},
    "rows_file": str(rows_path),
    "rows_file_sha256": sha256(rows_path.read_bytes()).hexdigest(),
}
(OUT / "questions.json").write_text(json.dumps(questions, indent=1) + "\n", encoding="utf-8")
print("musique rows", len(picked), "hop counts", questions["hop_counts"])

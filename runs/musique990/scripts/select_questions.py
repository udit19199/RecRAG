"""Freeze the MuSiQue 990-question stratified set.

Run from the repo root:
PYTHONPATH=. uv run python runs/musique990/scripts/select_questions.py
"""

import collections
import json
import random
import subprocess
from hashlib import sha256
from pathlib import Path

OUT = Path("runs/musique990")
UPSTREAM = Path("musique-upstream")
ROWS_SOURCE = UPSTREAM / "musique_ans_v1.0_dev.jsonl"
SEED = 42
PER_GROUP = 330

rows = [
    json.loads(line)
    for line in ROWS_SOURCE.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
if len(rows) != 2417:
    raise SystemExit(f"MuSiQue-Ans dev has {len(rows)} rows, expected 2417")


def step_group(row) -> str:
    return row["id"].split("hop", 1)[0] + "hop"


by_group = {}
for index, row in enumerate(rows):
    by_group.setdefault(step_group(row), []).append(index)
if sorted(by_group) != ["2hop", "3hop", "4hop"]:
    raise SystemExit(f"unexpected MuSiQue step groups {sorted(by_group)}")
rng = random.Random(SEED)
indices = sorted(
    index
    for group in sorted(by_group)
    for index in rng.sample(by_group[group], PER_GROUP)
)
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
    "sample": f"one random.Random({SEED}); sample 330 source indices per step group in 2hop, 3hop, 4hop order; all selected indices sorted",
    "indices": indices,
    "ids": [row["id"] for row in picked],
    "step_group_by_id": {row["id"]: step_group(row) for row in picked},
    "step_group_counts": {
        key: sum(step_group(row) == key for row in picked)
        for key in ["2hop", "3hop", "4hop"]
    },
    "hop_by_id": hop_by_id,
    "hop_counts": {key: hop_counts[key] for key in sorted(hop_counts)},
    "rows_file": str(rows_path),
    "rows_file_sha256": sha256(rows_path.read_bytes()).hexdigest(),
}
(OUT / "questions.json").write_text(
    json.dumps(questions, indent=1) + "\n", encoding="utf-8"
)
print(
    "musique rows",
    len(picked),
    "step groups",
    questions["step_group_counts"],
    "hop counts",
    questions["hop_counts"],
)

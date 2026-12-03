"""Answer one MuSiQue cell on the direct API with flex pricing.

  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/answer_cell_flex.py graphrag agent
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

for key in ("RECRAG_LLM_BASE_URL", "RECRAG_LLM_API_KEY", "RECRAG_RESPONSES_BASE_URL", "RECRAG_RESPONSES_API_KEY", "RECRAG_CHAT_BASE_URL"):
    os.environ.pop(key, None)
load_dotenv(ROOT / ".env", override=True)
os.environ["RECRAG_QUESTION_SERVICE_TIER"] = "flex"
os.environ["RECRAG_ANSWER_RESUME"] = "1"
os.environ["RECRAG_ANSWER_WORKERS"] = "3"

import benchmark  # noqa: E402

method, setup = sys.argv[1], sys.argv[2]
cell = ROOT / "runs/musique990/cells" / method / setup
benchmark.answer_saved(cell / "retrieval.jsonl")
rows = [l for l in (cell / "results.jsonl").read_text().splitlines() if l.strip()]
print("answered", len(rows))

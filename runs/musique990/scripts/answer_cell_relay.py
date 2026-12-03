"""Answer one MuSiQue cell through Relay (Codex) instead of the direct API.

  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/answer_cell_relay.py graphrag_nograph agent
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import yaml
from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=True)
key = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())["access"]["api-keys"][0]
os.environ["RECRAG_LLM_BASE_URL"] = "http://127.0.0.1:8317/v1"
os.environ["RECRAG_LLM_API_KEY"] = key
os.environ["RECRAG_RESPONSES_BASE_URL"] = "http://127.0.0.1:8317/v1"
os.environ["RECRAG_RESPONSES_API_KEY"] = key
os.environ.pop("RECRAG_QUESTION_SERVICE_TIER", None)
os.environ["RECRAG_ANSWER_RESUME"] = "1"
os.environ["RECRAG_ANSWER_WORKERS"] = "2"

import benchmark  # noqa: E402

method, setup = sys.argv[1], sys.argv[2]
cell = ROOT / "runs/musique990/cells" / method / setup
benchmark.answer_saved(cell / "retrieval.jsonl")
print("answered", len([l for l in (cell / "results.jsonl").read_text().splitlines() if l.strip()]))

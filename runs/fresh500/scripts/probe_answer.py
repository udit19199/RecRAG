"""Answer the Cypher probe rows with the same answer model, then judge them.

  PYTHONPATH=. .venv/bin/python runs/fresh500/scripts/probe_answer.py
"""

import json
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import yaml
from dotenv import load_dotenv

PROBE = ROOT / "runs/fresh500/work/cypher_probe"
FRESH = ROOT / "runs/fresh500"

load_dotenv(ROOT / ".env", override=True)
key = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())["access"]["api-keys"][0]
os.environ["RECRAG_LLM_BASE_URL"] = "http://127.0.0.1:8317/v1"
os.environ["RECRAG_LLM_API_KEY"] = key
os.environ["RECRAG_RESPONSES_BASE_URL"] = "http://127.0.0.1:8317/v1"
os.environ["RECRAG_RESPONSES_API_KEY"] = key
os.environ.pop("RECRAG_QUESTION_SERVICE_TIER", None)

import benchmark  # noqa: E402

settings = benchmark.Settings.model_validate(
    tomllib.loads((FRESH / "config.relay.toml").read_text())
)
(PROBE / "settings.json").write_text(settings.model_dump_json(indent=2))
benchmark.answer_saved(PROBE / "retrieval.jsonl")
rows = [json.loads(l) for l in (PROBE / "results.jsonl").read_text().splitlines() if l.strip()]
print("answered", len(rows), "empty", sum(1 for r in rows if not (r.get("answer") or "").strip()))

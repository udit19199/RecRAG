"""Build the RAPTOR tree or the HippoRAG index for MuSiQue 990.

Run RAPTOR in the main environment, HippoRAG in .venv-hipporag:
  PYTHONPATH=. .venv/bin/python runs/musique990/scripts/build_other.py raptor
  PYTHONPATH=. .venv-hipporag/bin/python runs/musique990/scripts/build_other.py hipporag
"""

import json
import os
import sys
import time
import tomllib
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

method = sys.argv[1] if len(sys.argv) > 1 else ""
if method not in {"raptor", "hipporag"}:
    raise SystemExit("method must be raptor or hipporag")

MUSIQUE = ROOT / "runs/musique990"
DATASET = "musique"
ROWS = MUSIQUE / "questions_rows.json"
RELAY_CONFIG = ROOT / "runs/fresh500/config.relay.toml"
os.environ["RECRAG_RUN_NAMESPACE"] = "musique990"
os.environ["RECRAG_MUSIQUE_ROWS"] = str(ROWS)
os.environ["RECRAG_CONFIG"] = str(RELAY_CONFIG)

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=True)
ROUTE = os.environ.get("RECRAG_ROUTE", "relay")
config_path = Path.home() / ".relay/config.yaml"
if config_path.exists():
    import yaml
    key = yaml.safe_load(config_path.read_text())["access"]["api-keys"][0]
else:
    env = Path.home() / ".relay_env"
    key = next(
        line.replace("export ", "").split("=", 1)[1].strip().strip('"').strip("'")
        for line in env.read_text().splitlines()
        if line.replace("export ", "").startswith("ANTHROPIC_API_KEY=")
    )
if ROUTE == "flex":
    os.environ["RECRAG_BUILD_SERVICE_TIER"] = "flex"
else:
    os.environ["RECRAG_LLM_BASE_URL"] = "http://127.0.0.1:8317/v1"
    os.environ["RECRAG_LLM_API_KEY"] = key
    os.environ["RECRAG_RESPONSES_BASE_URL"] = "http://127.0.0.1:8317/v1"
    os.environ["RECRAG_RESPONSES_API_KEY"] = key
os.environ.pop("RECRAG_CHAT_BASE_URL", None)

import benchmark
from cost import metering_builds
from dataset import load_musique_corpus

if method == "hipporag":
    from hipporag.information_extraction import openie_openai

    upstream_extract_ner = openie_openai._extract_ner_from_response

    def extract_named_entities(response):
        try:
            return upstream_extract_ner(response)
        except ValueError:
            pass
        try:
            return openie_openai._extract_json_list_field(response, "entities")
        except ValueError:
            if json.loads(response.strip() or "{}") == {}:
                return []
            raise

    openie_openai._extract_ner_from_response = extract_named_entities

    upstream_extract_json_list_field = openie_openai._extract_json_list_field

    def extract_json_list_field(response, field_name):
        try:
            return upstream_extract_json_list_field(response, field_name)
        except ValueError:
            if field_name == "triples":
                return upstream_extract_json_list_field(response, "triple_list")
            raise

    openie_openai._extract_json_list_field = extract_json_list_field

settings = benchmark.Settings.model_validate(
    tomllib.loads(RELAY_CONFIG.read_text(encoding="utf-8"))
)
pages = load_musique_corpus()
documents = benchmark.split_pages(pages)
corpus_key = sha256("\n\n".join(documents).encode()).hexdigest()


def write_status(stage: str, progress: str, error: str = "none") -> None:
    (MUSIQUE / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )


index_dir = MUSIQUE / method / "indexes" / benchmark.index_key(
    method, DATASET, corpus_key, settings
)
index_dir.mkdir(parents=True, exist_ok=True)
write_status("running", f"building {method} index over {len(documents)} chunks")
started = time.perf_counter()
try:
    with metering_builds(settings.pricing) as build_cost:
        with benchmark.method_setup(method)(settings, index_dir, DATASET) as pipeline:
            benchmark.search_method(
                benchmark.WARMUP_QUESTION,
                method=method,
                pipeline=pipeline,
                documents=documents,
                pages=pages,
                corpus_key=corpus_key,
                indexed_corpora=set(),
                index_dir=index_dir,
                top_k=settings.retrieval.top_k,
            )
except Exception as exc:
    write_status("failed", f"building {method}", repr(exc)[:300])
    raise

seconds = time.perf_counter() - started
(MUSIQUE / method / "build").mkdir(parents=True, exist_ok=True)
(MUSIQUE / method / "build" / "build_cost.json").write_text(
    json.dumps(
        {
            "cost": json.loads(build_cost.model_dump_json()),
            "billed_usd": build_cost.estimated_usd,
            "list_usd": build_cost.list_usd(settings.pricing),
        },
        indent=1,
    )
    + "\n"
)
(MUSIQUE / method / "build" / "build.json").write_text(
    json.dumps(
        {
            "method": method,
            "chunks": len(documents),
            "pages": len(pages),
            "corpus_sha256": corpus_key,
            "index_dir": str(index_dir),
            "seconds": seconds,
            "built_at": datetime.now(UTC).isoformat(),
        },
        indent=1,
    )
    + "\n"
)
write_status("done", f"built {method} in {round(seconds)}s over {len(documents)} chunks")
print("BUILT", method, round(seconds), "s")

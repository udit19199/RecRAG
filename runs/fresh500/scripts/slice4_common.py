"""Shared plumbing for slice 4: Relay, high-reasoning settings and cooldowns."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FRESH = ROOT / "runs/fresh500"
STATUS_DIR = FRESH / "status"
RELAY_URL = "http://127.0.0.1:8317/v1"


def relay_key() -> str:
    import yaml

    config = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())
    return config["access"]["api-keys"][0]


def relay_env() -> None:
    key = relay_key()
    os.environ["RECRAG_LLM_BASE_URL"] = RELAY_URL
    os.environ["RECRAG_LLM_API_KEY"] = key
    os.environ["RECRAG_RESPONSES_BASE_URL"] = RELAY_URL
    os.environ["RECRAG_RESPONSES_API_KEY"] = key
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    os.environ["RECRAG_ANSWER_RESUME"] = "1"


def install_high_settings() -> None:
    """Let the frozen benchmark read reasoning_effort=high without editing it."""
    import benchmark

    class HighLLMSettings(benchmark.LLMSettings):
        reasoning_effort: str = "medium"

    class HighSettings(benchmark.Settings):
        llm: HighLLMSettings

    benchmark.Settings = HighSettings


def relay_reset_seconds(exc: BaseException) -> int | None:
    text = str(exc)
    if "429" not in text and "cooldown" not in text and "rate_limit" not in text:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    if not match:
        return 30
    return max(5, int(match.group(1)) + 5)


def embedding_credits_exhausted(exc: BaseException) -> bool:
    return "credit_balance_exhausted" in str(exc)


def patch_answer_cooldown() -> None:
    """Retry Relay-cooldown answer calls after their stated reset, never in a tight loop."""
    from rag_retrieval import ResponsesLLM

    if getattr(ResponsesLLM.infer, "_slice4_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(20):
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:  # noqa: BLE001 - only cooldowns are retried
                seconds = relay_reset_seconds(exc)
                if seconds is None or attempt == 19:
                    raise
                print(f"Relay cooldown: sleeping {seconds}s before retrying the answer", flush=True)
                time.sleep(seconds)

    infer._slice4_cooldown = True  # type: ignore[attr-defined]
    ResponsesLLM.infer = infer


def prepare_relay_high() -> None:
    install_high_settings()
    relay_env()
    patch_answer_cooldown()
    os.environ["RECRAG_CONFIG"] = str(FRESH / "config.relay.toml")
    os.environ["RECRAG_ANSWER_WORKERS"] = "3"


def patch_graph_index_for_existing_medium_index() -> None:
    """Keep using the existing medium-built MultiHop graph index.

    The index key includes construction reasoning effort. This run changes only
    question-time reasoning, and no construction is allowed, so the key lookup is
    pinned to the frozen config while the live agent still reads config.relay.toml.
    """
    import graphrag_retrieval

    original = graphrag_retrieval.graph_index_key

    def existing_index_key(corpus_key: str, dataset: str) -> str:
        current = os.environ.get("RECRAG_CONFIG")
        os.environ["RECRAG_CONFIG"] = str(ROOT / "config.toml")
        try:
            return original(corpus_key, dataset)
        finally:
            if current is None:
                os.environ.pop("RECRAG_CONFIG", None)
            else:
                os.environ["RECRAG_CONFIG"] = current

    graphrag_retrieval.graph_index_key = existing_index_key


def write_slice_status(stage: str, progress: str, error: str = "none") -> None:
    from datetime import UTC, datetime

    STATUS_DIR.mkdir(parents=True, exist_ok=True)
    text = (
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
    )
    (STATUS_DIR / "slice4.md").write_text(text)
    run_dir = STATUS_DIR / "slice4-run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "STATUS.md").write_text(text)

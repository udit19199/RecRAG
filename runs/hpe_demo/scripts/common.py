"""Shared pieces of the HPE release-notes demo (runs/hpe_demo/SPEC.md)."""

import json
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from benchmark import NEWS_QA_INSTRUCTION, Message, Settings
from evals.qa_metrics import benchmark_prompt

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "runs/hpe_demo"
LOCAL = Path.home() / "Workspace/local/hpe/demo-hpe-docs"
TITLE = "AOS-CX 8100 Release Notes, version "


class Gold(BaseModel):
    doc: str
    phrase: str


class Question(BaseModel):
    id: str
    question: str
    answer: str
    accept: list[str]
    gold: list[Gold]


class SavedRun(BaseModel):
    id: str
    passages: int
    right: int
    answers: list[object]


def load_runs(question_id: str) -> list[SavedRun]:
    rows = json.loads((HERE / "results.json").read_text())["results"]
    return [run for run in map(SavedRun.model_validate, rows) if run.id == question_id]


def norm(text: str) -> str:
    return " ".join(text.replace("‐", " ").replace("‑", " ").replace("-", " ").lower().split())


def load_questions() -> list[Question]:
    rows = json.loads((HERE / "questions.json").read_text())["questions"]
    return [Question.model_validate(row) for row in rows]


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env", override=True)
    return Settings.model_validate(tomllib.loads((ROOT / "config.toml").read_text()))


def gold_ranks(question: Question, passages: list[str]) -> list[int | None]:
    return [
        next(
            (i + 1 for i, p in enumerate(passages)
             if norm(p).startswith(norm(TITLE + g.doc)) and norm(g.phrase) in norm(p)),
            None,
        )
        for g in question.gold
    ]


def is_right(question: Question, reply: str) -> bool:
    return any(norm(a) in norm(reply) for a in question.accept)


def ask(llm, passages: list[str], question: str) -> str:
    return llm.infer([
        Message(role="system", content=NEWS_QA_INSTRUCTION).model_dump(),
        Message(role="user", content=benchmark_prompt("\n\n".join(passages), question)).model_dump(),
    ])[0]

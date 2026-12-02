"""Compare RAG, RAPTOR, HippoRAG, and Agentic Hybrid RAG on shared questions."""

from __future__ import annotations

import argparse
import logging
import os
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from time import perf_counter
from typing import Any, Literal

import tiktoken
from dotenv import load_dotenv
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt

from cost import (
    MeteredClient,
    Pricing,
    QuestionCost,
    measure,
    metering_builds,
    unmetered,
)
from dataset import (
    DATASET_SOURCES,
    SourcePage,
    get_source,
    load_hotpotqa_corpus,
    load_musique_corpus,
    load_natural_questions_corpus,
    natural_questions_corpus_rows,
)
from evals.qa_metrics import (
    benchmark_prompt,
    hotpotqa_f1,
    score_novelqa_answer,
    score_qa_answer,
)

ROOT = Path(__file__).resolve().parent
CHUNK_SIZE = 256
CHUNK_OVERLAP = 20
TOP_K = 10
Method = Literal["rag", "hipporag", "raptor", "graphrag"]
# Warm-up runs one unscored question before timing starts, so lazy index loads
# are not billed to the first measured question. It is outside every question
# set; an overlapping question would warm the provider's prompt cache for it.
WARMUP_QUESTION = "Which technology company was mentioned most often in October 2023?"
# A failed question is retried, then scored wrong; this many failures in a row
# means the setup is broken, so the run stops instead of scoring everything 0.
QUESTION_ATTEMPTS = 2
MAX_CONSECUTIVE_FAILURES = 3


class Message(BaseModel):
    role: str
    content: str


class RetrievalOptions(BaseModel):
    top_k: PositiveInt = TOP_K
    rerank: bool = False
    rerank_candidate_k: PositiveInt = 20
    rerank_top_k: PositiveInt = TOP_K
    ircot: bool = False
    max_steps: PositiveInt = 2


class ReasoningStep(BaseModel):
    retrieval_query: str
    text: str


class FailedAttempt(BaseModel):
    error: str
    seconds: float


class BuildCostReport(BaseModel):
    """Index-build spend of one run; empty when every index was already built."""

    cost: QuestionCost
    list_usd: float | None
    billed_usd: float | None


IRCOT_INSTRUCTION = (
    "You serve as an intelligent assistant, adept at facilitating users through complex, multi-hop reasoning "
    "across multiple documents. This task is illustrated through demonstrations, each consisting of a document "
    "set paired with a relevant question and its multi-hop reasoning thoughts. Your task is to generate one thought "
    "for current step, DON'T generate the whole thoughts at once! If you reach what you believe to be the final step, "
    'start with "So the answer is:".'
)
QA_INSTRUCTION = (
    "You are an AI assistant that answers questions using the provided context. "
    "Always base your answers only on the given context and provide clear, concise, "
    "and accurate responses. You must give ONLY the answer as a single word or "
    "phrase. Do not give additional information. If the provided information is "
    "insufficient to answer the question, respond 'Insufficient Information'."
)
NEWS_QA_INSTRUCTION = (
    "You are an AI assistant that answers questions using the provided context. "
    "Always base your answers strictly on the given context and provide clear, concise, and accurate responses."
    " Follow these rules when answering:"
    " 1. If the question requires inference (e.g., identifying an entity, extracting information, or summarizing context), "
    "provide the answer as the relevant entity or a short phrase."
    " 2. If the question cannot be answered with the provided context, respond ONLY with 'Insufficient Information'."
    " 3. For binary questions (e.g., those starting with 'Does', 'Was', 'Is', etc.), respond ONLY with 'Yes' or 'No'."
)
# Forced-answer control (runs/selection/SPEC.md, 27 Nov 2026): NEWS_QA_INSTRUCTION with rule 2
# replaced, so the model may not answer 'Insufficient Information'. Used only when
# RECRAG_FORCED_ANSWER=1.
NEWS_QA_FORCED_INSTRUCTION = (
    "You are an AI assistant that answers questions using the provided context. "
    "Always base your answers strictly on the given context and provide clear, concise, and accurate responses."
    " Follow these rules when answering:"
    " 1. If the question requires inference (e.g., identifying an entity, extracting information, or summarizing context), "
    "provide the answer as the relevant entity or a short phrase."
    " 2. Always give an answer. Never respond 'Insufficient Information'; if the context does not settle the question, "
    "give your best answer."
    " 3. For binary questions (e.g., those starting with 'Does', 'Was', 'Is', etc.), respond ONLY with 'Yes' or 'No'."
)
NOVELQA_QA_INSTRUCTION = (
    "Answer only from the provided context. If the question lists options, "
    "return only the letter of the best option. Otherwise, give a short answer."
)


class RetrievedContext(BaseModel):
    passages: list[str]
    scores: list[float]
    construction_seconds: float
    retrieval_seconds: float
    # Agentic Hybrid RAG only: each kept item as its tool returned it (passages
    # holds what the answer model reads), and every tool call the agent made.
    evidence: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class LLMSettings(BaseModel):
    model: str
    reasoning_effort: Literal["medium"] = "medium"
    timeout: PositiveFloat


class EmbeddingSettings(BaseModel):
    model: str
    dimensions: PositiveInt
    timeout: PositiveFloat


class HippoSettings(BaseModel):
    max_output_tokens: PositiveInt
    construction_model: str | None = None


class CorpusManifest(BaseModel):
    start: int
    records: int
    page_entries: int
    chunks: int
    sha256: str


class Settings(BaseModel):
    llm: LLMSettings
    embedding: EmbeddingSettings
    hipporag: HippoSettings | None = None
    # The [graphrag] section of config.toml as written, so each run records
    # the agent and Cypher settings it used.
    graphrag: dict[str, Any] | None = None
    pricing: Pricing = Field(default_factory=Pricing)
    retrieval: RetrievalOptions = Field(default_factory=RetrievalOptions)
    input_source: str = "official"
    paper_data: Path | None = None
    upstream_commit: str = "d2a0c0c0deb0903d60338d3c416ccd6f9544267c"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str = "stop"


class SavedRetrieval(BaseModel):
    method: Method
    dataset: str
    record_id: str
    question_type: str | None
    question: str
    canonical_answer: str | None
    expected_answers: list[str]
    supporting_sentences: list[str]
    retrieval: RetrievedContext
    index_dir: Path
    storage_mb: float
    llm_usage: list[Usage]
    question_cost: QuestionCost | None = None
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)
    complexity: str | None = None
    corpus_sha256: str | None = None
    retrieval_error: str | None = None
    failed_attempts: list[FailedAttempt] = Field(default_factory=list)
    started_at: datetime | None = None
    concurrency: int | None = None


class BaselineResult(BaseModel):
    method: Method
    dataset: str
    record_id: str
    question_type: str | None
    question: str
    prompt: str
    answer: str
    embedding_model: str
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    chunk_unit: Literal["tokens", "characters"] = "tokens"
    top_k: int = TOP_K
    expected_answers: list[str]
    supporting_sentences: list[str]
    retrieved_context: list[str]
    retrieval_scores: list[float]
    exact_match: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    overlap_accuracy: float | None
    retrieval_accuracy: float | None
    retrieved_tokens: int
    storage_mb: float
    construction_seconds: float
    retrieval_seconds: float
    answer_seconds: float
    retrieval_and_answer_seconds: float
    llm_usage: list[Usage]
    question_cost: QuestionCost | None = None
    estimated_question_cost_usd: float | None = None
    list_question_cost_usd: float | None = None
    model_seconds: float | None = None
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)
    complexity: str | None = None
    corpus_sha256: str | None = None
    retrieval_error: str | None = None
    failed_attempts: list[FailedAttempt] = Field(default_factory=list)
    started_at: datetime | None = None
    answer_started_at: datetime | None = None
    concurrency: int | None = None


class CategorySummary(BaseModel):
    question_type: str
    count: int
    accuracy: float | None
    complexity: str | None = None


class BaselineSummary(BaseModel):
    method: Method
    dataset: str
    count: int
    precision: float | None
    recall: float | None
    f1: float | None
    exact_match: float | None
    overlap_accuracy: float | None
    retrieval_accuracy: float | None
    total_construction_seconds: float
    mean_retrieval_seconds: float
    mean_answer_seconds: float
    mean_retrieved_tokens: float
    total_storage_mb: float
    categories: list[CategorySummary]
    total_question_cost_usd: float | None = None
    mean_question_cost_usd: float | None = None
    mean_retrieval_and_answer_seconds: float = 0
    options: RetrievalOptions = Field(default_factory=RetrievalOptions)
    novelqa_categories: list[CategorySummary] = Field(default_factory=list)


def split_pages(pages: Sequence[SourcePage]) -> list[str]:
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.schema import MetadataMode

    # Both retrievers must see the same titled chunks before their indexes diverge.
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[str] = []
    for page in pages:
        document = Document(text="\n\n".join(page.passages))
        document.metadata["title"] = page.title
        chunks.extend(
            f"{page.title}\n{node.get_content(metadata_mode=MetadataMode.NONE)}"
            for node in splitter.get_nodes_from_documents([document])
        )
    return chunks


def index_size_mb(index_dir: Path) -> float:
    return (
        sum(
            path.stat().st_size
            for path in index_dir.rglob("*")
            if path.is_file() and "responses_cache" not in path.parts
        )
        / 1_000_000
    )


def mean_score(values: Sequence[float | None]) -> float | None:
    scored = [value for value in values if value is not None]
    return fmean(scored) if scored else None


def refine_retrieval(
    question: str,
    initial: RetrievedContext,
    search: Callable[[str], RetrievedContext],
    llm,
    options: RetrievalOptions,
    reranker,
) -> list[ReasoningStep]:
    """Keep the upstream IRCoT union, or rerank once to ten evidence items."""
    if options.rerank:
        if initial.passages:
            scores = reranker.predict(
                [[question, passage] for passage in initial.passages]
            )
            order = sorted(
                range(len(scores)), key=lambda index: float(scores[index]), reverse=True
            )
            initial.passages = [
                initial.passages[index] for index in order[: options.rerank_top_k]
            ]
            initial.scores = [
                float(scores[index]) for index in order[: options.rerank_top_k]
            ]
        return []
    if not options.ircot:
        return []
    steps: list[ReasoningStep] = []
    seen = {" ".join(passage.split()) for passage in initial.passages}
    for _ in range(options.max_steps):
        context = "\n\n".join(initial.passages)
        previous = " ".join(step.text for step in steps)
        text = llm.infer(
            [
                Message(role="system", content=IRCOT_INSTRUCTION).model_dump(),
                Message(
                    role="user",
                    content=f"Context:\n{context}\n\nQuestion: {question}\nThought: {previous}",
                ).model_dump(),
            ]
        )[0]
        steps.append(
            ReasoningStep(
                retrieval_query=question if not steps else steps[-1].text, text=text
            )
        )
        if "So the answer is:" in text:
            break
        # Upstream retrieves after each nonfinal thought, including the last step.
        added = search(text)
        for passage, score in zip(added.passages, added.scores, strict=True):
            key = " ".join(passage.split())
            if key not in seen:
                seen.add(key)
                initial.passages.append(passage)
                initial.scores.append(score)
    return steps


def search_method(
    question: str,
    *,
    method: Method,
    pipeline,
    documents: list[str],
    pages: Sequence[SourcePage],
    corpus_key: str,
    indexed_corpora: set[str],
    index_dir: Path,
    top_k: int,
) -> RetrievedContext:
    if method == "hipporag":
        from hipporag_retrieval import retrieve

        return retrieve(
            pipeline=pipeline,
            documents=documents,
            corpus_key=corpus_key,
            indexed_corpora=indexed_corpora,
            question=question,
            top_k=top_k,
        )
    if method == "raptor":
        from raptor_retrieval import retrieve as retrieve_raptor

        return retrieve_raptor(
            documents=documents,
            question=question,
            index_dir=index_dir,
            embeddings=pipeline.embeddings,
            llm=pipeline.llm,
            top_k=top_k,
        )
    if method == "graphrag":
        from graphrag_retrieval import retrieve as retrieve_graph

        return retrieve_graph(
            rag=pipeline.rag,
            pages=pages,
            question=question,
            index_dir=index_dir,
            top_k=top_k,
        )
    from rag_retrieval import retrieve as retrieve_dense

    return retrieve_dense(
        documents=documents,
        question=question,
        index_dir=index_dir,
        embeddings=pipeline.embeddings,
        top_k=top_k,
    )


def run(
    method: Method,
    dataset: str,
    start: int,
    records: int,
    options: RetrievalOptions | None = None,
    paper_data: Path | None = None,
    record_indices: Sequence[int] | None = None,
) -> Path:
    config_path = Path(os.environ.get("RECRAG_CONFIG", ROOT / "config.toml"))
    settings = Settings.model_validate(tomllib.loads(config_path.read_text()))
    if options is not None:
        settings.retrieval = options
    options = settings.retrieval
    settings.input_source = "paper_processed" if paper_data is not None else "official"
    settings.paper_data = paper_data
    if options.ircot and options.rerank:
        raise ValueError(
            "Use separate IRCoT and reranking runs, as in the paper's comparisons."
        )
    reranker = None
    if options.rerank:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder("BAAI/bge-reranker-large")
    load_dotenv(ROOT / ".env", override=True)
    source = get_source(dataset, paper_data=paper_data)
    namespace = os.environ.get("RECRAG_RUN_NAMESPACE")
    run_root = ROOT / "runs" / namespace if namespace else ROOT / "runs"
    run_dir = run_root / method / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    (run_dir / "settings.json").write_text(settings.model_dump_json(indent=2))
    retrieval_path = run_dir / "retrieval.jsonl"
    selected_records = [
        source.load_record(index)
        for index in (record_indices or range(start, start + records))
    ]
    shared_documents: list[str] = []
    corpus_pages: Sequence[SourcePage] = []
    nq_rows = (
        natural_questions_corpus_rows() if dataset == "natural_questions" else None
    )
    shared = dataset in {"hotpotqa", "musique"} or nq_rows is not None
    if shared:
        corpus_pages = (
            load_natural_questions_corpus(nq_rows)
            if nq_rows is not None
            else load_musique_corpus()
            if dataset == "musique"
            else load_hotpotqa_corpus()
        )
        shared_documents = split_pages(corpus_pages)
        corpus_key = sha256("\n\n".join(shared_documents).encode()).hexdigest()
        (run_dir / "corpus.json").write_text(
            CorpusManifest(
                start=start,
                records=len(selected_records),
                page_entries=len(corpus_pages),
                chunks=len(shared_documents),
                sha256=corpus_key,
            ).model_dump_json(indent=2)
        )
    cached_pages: Sequence[SourcePage] | None = None
    documents: list[str] = []
    indexed_corpora: set[str] = set()
    concurrency = int(os.environ.get("RECRAG_CONCURRENCY", "1"))
    warm_up = os.environ.get("RECRAG_WARMUP", "1") != "0"
    attempts = int(os.environ.get("RECRAG_QUESTION_ATTEMPTS", QUESTION_ATTEMPTS))
    # One pipeline per index for the whole run: reopening it per question put
    # index loading inside some methods' timers (HippoRAG reloaded its graph).
    pipelines = ExitStack()
    open_dir: Path | None = None
    pipeline = None
    consecutive_failures = 0
    with pipelines, metering_builds(settings.pricing) as build_cost:
        for record in selected_records:
            if shared:
                documents = shared_documents
            elif record.pages is not cached_pages:
                documents = split_pages(record.pages)
                cached_pages = record.pages
            corpus_key = sha256("\n\n".join(documents).encode()).hexdigest()
            index_dir = (
                run_root
                / method
                / "indexes"
                / index_key(method, dataset, corpus_key, settings)
            )
            if index_dir != open_dir:
                pipelines.close()
                pipeline = pipelines.enter_context(
                    method_setup(method)(settings, index_dir, dataset)
                )
                open_dir = index_dir
                warmed = not warm_up
            search = partial(
                search_method,
                method=method,
                pipeline=pipeline,
                documents=documents,
                pages=corpus_pages if shared else record.pages,
                corpus_key=corpus_key,
                indexed_corpora=indexed_corpora,
                index_dir=index_dir,
                top_k=(options.rerank_candidate_k if options.rerank else options.top_k),
            )
            if pipeline is None:
                raise RuntimeError("No retrieval pipeline was opened.")
            if not warmed:
                # Builds still reach the build meter: indexing() overrides this.
                with unmetered():
                    search(WARMUP_QUESTION)
                warmed = True
            started_at = datetime.now(UTC)
            failures: list[FailedAttempt] = []
            retrieval: RetrievedContext | None = None
            steps: list[ReasoningStep] = []
            # Every attempt stays inside one meter: failed attempts are real spend.
            with measure(settings.pricing) as question_cost:
                for _ in range(attempts):
                    started = perf_counter()
                    try:
                        retrieval = search(record.question)
                        steps = refine_retrieval(
                            record.question,
                            retrieval,
                            search,
                            pipeline.llm,
                            options,
                            reranker,
                        )
                    except Exception as exc:  # noqa: BLE001 - any failure is scored as wrong
                        failures.append(
                            FailedAttempt(
                                error=repr(exc)[:500], seconds=perf_counter() - started
                            )
                        )
                        retrieval = None
                        continue
                    retrieval.retrieval_seconds = (
                        perf_counter() - started - retrieval.construction_seconds
                    )
                    break
            failed = retrieval is None
            consecutive_failures = consecutive_failures + 1 if failed else 0
            saved = SavedRetrieval(
                method=method,
                dataset=dataset,
                record_id=record.id,
                question_type=getattr(record, "question_type", None),
                question=record.question,
                canonical_answer=record.answer,
                expected_answers=list(record.answer_aliases()),
                supporting_sentences=list(record.supporting_sentences()),
                retrieval=retrieval
                or RetrievedContext(
                    passages=[], scores=[], construction_seconds=0, retrieval_seconds=0
                ),
                index_dir=index_dir,
                storage_mb=index_size_mb(index_dir),
                llm_usage=[
                    Usage(
                        prompt_tokens=call.input_tokens,
                        completion_tokens=call.output_tokens,
                        total_tokens=call.input_tokens + call.output_tokens,
                    )
                    for call in question_cost.calls
                    if call.kind == "responses"
                ],
                question_cost=question_cost,
                reasoning_steps=steps,
                options=options,
                complexity=getattr(record, "complexity", None),
                corpus_sha256=corpus_key,
                retrieval_error=failures[-1].error if failed else None,
                failed_attempts=failures,
                started_at=started_at,
                concurrency=concurrency,
            )
            with retrieval_path.open("a", encoding="utf-8") as file:
                file.write(saved.model_dump_json() + "\n")
            print(f"{method}: saved retrieval for {record.id}", flush=True)
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError(
                    f"{consecutive_failures} questions failed in a row; "
                    f"last error: {saved.retrieval_error}"
                )
    (run_dir / "build_cost.json").write_text(
        BuildCostReport(
            cost=build_cost,
            list_usd=build_cost.list_usd(settings.pricing),
            billed_usd=build_cost.estimated_usd,
        ).model_dump_json(indent=2)
    )
    return answer_saved(retrieval_path)


def index_key(method: Method, dataset: str, corpus_key: str, settings: Settings) -> str:
    if method == "graphrag":
        from graphrag_retrieval import graph_index_key

        return graph_index_key(corpus_key, dataset)
    return sha256(
        (
            corpus_key
            + settings.embedding.model_dump_json()
            + settings.llm.model_dump_json()
            + method
            + (
                "paper-chunks256-overlap20-v4-native-extraction-prompt"
                if method == "hipporag"
                else "paper-chunks256-overlap20-v7-raptor-checkpoints-capped-summaries"
                if method == "raptor"
                else "paper-chunks256-overlap20-v2"
            )
            + (
                # exclude_none: fields added later with no value must not
                # change the key and orphan an existing index.
                settings.hipporag.model_dump_json(exclude_none=True)
                if method == "hipporag" and settings.hipporag
                else ""
            )
        ).encode()
    ).hexdigest()


def method_setup(method: Method):
    if method == "hipporag":
        from hipporag_retrieval import setup
    elif method == "graphrag":
        from graphrag_retrieval import setup
    else:
        from rag_retrieval import setup
    return setup


def answer_saved(retrieval_path: Path) -> Path:
    """Use the same answer client for both methods, reading only saved evidence."""
    from openai import OpenAI

    from rag_retrieval import ResponsesLLM

    run_dir = retrieval_path.parent
    settings = Settings.model_validate_json((run_dir / "settings.json").read_text())
    load_dotenv(ROOT / ".env", override=True)
    with retrieval_path.open(encoding="utf-8") as retrieval_file:
        saved_records = [
            SavedRetrieval.model_validate_json(line)
            for line in retrieval_file
            if line.strip()
        ]
    if not saved_records:
        raise ValueError("The retrieval file contains no questions.")
    method = saved_records[0].method
    dataset = saved_records[0].dataset
    if any(
        saved.method != method
        or saved.dataset != dataset
        or saved.options != saved_records[0].options
        for saved in saved_records
    ):
        raise ValueError(
            "The retrieval file mixes methods, datasets, or retrieval options."
        )
    results_path = run_dir / "results.jsonl"
    tokenizer = tiktoken.get_encoding("cl100k_base")
    index_dirs = {saved.index_dir for saved in saved_records}
    # RECRAG_ANSWER_RESUME=1 keeps answered rows of results.jsonl and answers the
    # rest; RECRAG_ANSWER_WORKERS answers that many questions at once. Both are
    # off by default (runs/budget_ladder/SPEC.md).
    retrieval_failed = {
        saved.record_id for saved in saved_records if saved.retrieval_error
    }
    results: list[BaselineResult] = (
        [
            result
            for result in map(
                BaselineResult.model_validate_json,
                filter(str.strip, results_path.open(encoding="utf-8")),
            )
            if result.answer or result.record_id in retrieval_failed
        ]
        if os.environ.get("RECRAG_ANSWER_RESUME") == "1" and results_path.exists()
        else []
    )
    workers = int(os.environ.get("RECRAG_ANSWER_WORKERS", "1"))
    kept = {result.record_id for result in results}
    pending = [saved for saved in saved_records if saved.record_id not in kept]
    if results:
        results_path.write_text(
            "".join(result.model_dump_json() + "\n" for result in results)
        )
    with (
        OpenAI(
            timeout=settings.llm.timeout,
            max_retries=0,
            base_url=os.environ.get("RECRAG_CHAT_BASE_URL")
            or os.environ.get("RECRAG_LLM_BASE_URL"),
            api_key="ollama"
            if os.environ.get("RECRAG_CHAT_BASE_URL")
            else os.environ.get("RECRAG_LLM_API_KEY"),
            http_client=MeteredClient(timeout=settings.llm.timeout),
        ) as client,
        ThreadPoolExecutor(workers) as pool,
    ):

        def answer_one(saved: SavedRetrieval) -> BaselineResult:
            llm = ResponsesLLM(client, settings)
            retrieved_context = saved.retrieval.passages
            retrieval_scores = saved.retrieval.scores
            construction_seconds = saved.retrieval.construction_seconds
            retrieval_seconds = saved.retrieval.retrieval_seconds
            storage_mb = saved.storage_mb
            context = "\n\n".join(retrieved_context)
            prompt = benchmark_prompt(context, saved.question)
            answer_started_at = datetime.now(UTC)
            started = perf_counter()
            answer = ""
            answer_failures: list[FailedAttempt] = []
            with measure(settings.pricing) as answer_cost:
                # A question whose retrieval failed gets no answer call and
                # scores 0; an answer call that keeps failing scores 0 as well.
                for _ in range(0 if saved.retrieval_error else QUESTION_ATTEMPTS):
                    attempt_started = perf_counter()
                    try:
                        answer = llm.infer(
                            [
                                Message(
                                    role="system",
                                    content=(
                                        NEWS_QA_FORCED_INSTRUCTION
                                        if os.environ.get("RECRAG_FORCED_ANSWER") == "1"
                                        else NEWS_QA_INSTRUCTION
                                    )
                                    if dataset == "multihop_rag"
                                    else NOVELQA_QA_INSTRUCTION
                                    if dataset == "novelqa"
                                    else QA_INSTRUCTION,
                                ).model_dump(),
                                Message(role="user", content=prompt).model_dump(),
                            ]
                        )[0]
                        break
                    except Exception as exc:  # noqa: BLE001 - scored as wrong
                        answer_failures.append(
                            FailedAttempt(
                                error=repr(exc)[:500],
                                seconds=perf_counter() - attempt_started,
                            )
                        )
            answer_seconds = perf_counter() - started
            question_cost = (
                QuestionCost(
                    calls=saved.question_cost.calls + answer_cost.calls,
                    missing_usage_calls=saved.question_cost.missing_usage_calls
                    + answer_cost.missing_usage_calls,
                    failed_calls=saved.question_cost.failed_calls
                    + answer_cost.failed_calls,
                )
                if saved.question_cost is not None
                else None
            )
            expected_answers = list(saved.expected_answers)
            canonical_answer = saved.canonical_answer
            metrics = (
                score_novelqa_answer(answer, canonical_answer, prompt)
                if dataset == "novelqa" and canonical_answer is not None
                else score_qa_answer(
                    answer,
                    expected_answers,
                    canonical_answer,
                    prompt,
                    multihop_rag=dataset == "multihop_rag",
                )
                if canonical_answer is not None and expected_answers
                else None
            )
            if dataset == "hotpotqa" and metrics is not None:
                precision, recall, f1 = hotpotqa_f1(answer, expected_answers)
                metrics = metrics.model_copy(
                    update={"precision": precision, "recall": recall, "f1": f1}
                )
            result = BaselineResult(
                method=method,
                dataset=dataset,
                record_id=saved.record_id,
                question_type=saved.question_type,
                question=saved.question,
                prompt=prompt,
                answer=answer,
                embedding_model=settings.embedding.model,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                chunk_unit="tokens",
                top_k=saved.options.top_k,
                expected_answers=expected_answers,
                supporting_sentences=list(saved.supporting_sentences),
                retrieved_context=retrieved_context,
                retrieval_scores=retrieval_scores,
                exact_match=metrics.exact_match if metrics is not None else None,
                precision=metrics.precision if metrics is not None else None,
                recall=metrics.recall if metrics is not None else None,
                f1=metrics.f1 if metrics is not None else None,
                # The paper uses any shared word for MultiHop-RAG accuracy.
                overlap_accuracy=(
                    metrics.overlap_accuracy if metrics is not None else None
                ),
                # Its retrieval check searches the entire unnormalized QA prompt.
                retrieval_accuracy=(
                    metrics.retrieval_accuracy if metrics is not None else None
                ),
                retrieved_tokens=len(tokenizer.encode(context)),
                storage_mb=storage_mb,
                construction_seconds=construction_seconds,
                retrieval_seconds=retrieval_seconds,
                answer_seconds=answer_seconds,
                retrieval_and_answer_seconds=retrieval_seconds + answer_seconds,
                llm_usage=saved.llm_usage + llm.usage,
                question_cost=question_cost,
                estimated_question_cost_usd=question_cost.estimated_usd
                if question_cost is not None
                else None,
                list_question_cost_usd=question_cost.list_usd(settings.pricing)
                if question_cost is not None
                else None,
                model_seconds=question_cost.model_seconds
                if question_cost is not None
                else None,
                reasoning_steps=saved.reasoning_steps,
                options=saved.options,
                complexity=saved.complexity,
                corpus_sha256=saved.corpus_sha256,
                retrieval_error=saved.retrieval_error
                or (
                    answer_failures[-1].error
                    if not answer and answer_failures
                    else None
                ),
                failed_attempts=saved.failed_attempts + answer_failures,
                started_at=saved.started_at,
                answer_started_at=answer_started_at,
                concurrency=saved.concurrency,
            )
            return result

        answered = (
            map(answer_one, pending) if workers == 1 else pool.map(answer_one, pending)
        )
        for index, result in enumerate(answered, start=len(results)):
            results.append(result)
            with results_path.open(
                "w" if index == 0 else "a", encoding="utf-8"
            ) as file:
                file.write(result.model_dump_json() + "\n")
            print(
                f"{method} record {index}: "
                + (
                    f"EM={result.exact_match:.2f}, F1={result.f1:.2f}"
                    if result.exact_match is not None and result.f1 is not None
                    else "unscored (no gold answer)"
                ),
                flush=True,
            )
    summary = BaselineSummary(
        method=method,
        dataset=dataset,
        count=len(results),
        options=saved_records[0].options,
        total_question_cost_usd=(
            sum(result.estimated_question_cost_usd or 0 for result in results)
            if all(result.estimated_question_cost_usd is not None for result in results)
            else None
        ),
        mean_question_cost_usd=(
            fmean(result.estimated_question_cost_usd or 0 for result in results)
            if all(result.estimated_question_cost_usd is not None for result in results)
            else None
        ),
        mean_retrieval_and_answer_seconds=fmean(
            result.retrieval_and_answer_seconds for result in results
        ),
        precision=mean_score([result.precision for result in results]),
        recall=mean_score([result.recall for result in results]),
        f1=mean_score([result.f1 for result in results]),
        exact_match=mean_score([result.exact_match for result in results]),
        overlap_accuracy=mean_score([result.overlap_accuracy for result in results]),
        retrieval_accuracy=mean_score(
            [result.retrieval_accuracy for result in results]
        ),
        total_construction_seconds=sum(
            result.construction_seconds for result in results
        ),
        mean_retrieval_seconds=fmean(result.retrieval_seconds for result in results),
        mean_answer_seconds=fmean(result.answer_seconds for result in results),
        mean_retrieved_tokens=fmean(result.retrieved_tokens for result in results),
        total_storage_mb=sum(
            next(
                saved.storage_mb
                for saved in reversed(saved_records)
                if saved.index_dir == path
            )
            for path in index_dirs
        ),
        categories=[
            CategorySummary(
                question_type=question_type,
                count=sum(result.question_type == question_type for result in results),
                accuracy=mean_score(
                    [
                        result.overlap_accuracy
                        for result in results
                        if result.question_type == question_type
                    ]
                ),
            )
            for question_type in sorted(
                {result.question_type for result in results if result.question_type}
            )
        ],
        novelqa_categories=[
            CategorySummary(
                question_type=aspect,
                complexity=complexity,
                count=sum(
                    result.question_type == aspect and result.complexity == complexity
                    for result in results
                ),
                accuracy=mean_score(
                    [
                        result.exact_match
                        for result in results
                        if result.question_type == aspect
                        and result.complexity == complexity
                    ]
                ),
            )
            for complexity in sorted(
                {result.complexity for result in results if result.complexity}
            )
            for aspect in sorted(
                {result.question_type for result in results if result.question_type}
            )
            if dataset == "novelqa"
            and any(
                result.question_type == aspect and result.complexity == complexity
                for result in results
            )
        ],
    )
    (run_dir / "summary.json").write_text(summary.model_dump_json(indent=2))
    return results_path


def main(default_method: Method = "hipporag") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=["rag", "hipporag", "raptor", "graphrag"],
        default=default_method,
    )
    parser.add_argument(
        "--dataset",
        choices=[source.name for source in DATASET_SOURCES],
        default="hotpotqa",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--records", type=int, default=1)
    parser.add_argument("--topk", type=int, default=TOP_K)
    parser.add_argument("--rerank-candidates", type=int, default=20)
    parser.add_argument("--rerank-topk", type=int, default=TOP_K)
    parser.add_argument("--max-steps", type=int, default=2)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--rerank", action="store_true")
    variants.add_argument("--ircot", action="store_true")
    parser.add_argument(
        "--paper-data",
        type=Path,
        help="Directory containing the authors' processed dataset JSON files.",
    )
    parser.add_argument(
        "--answer-from",
        type=Path,
        metavar="RETRIEVAL_JSONL",
        help="Generate and score answers from saved retrieval, without searching again.",
    )
    args = parser.parse_args()
    if args.start < 0 or args.records < 1:
        parser.error("--start must be nonnegative and --records must be positive")
    if min(args.topk, args.rerank_candidates, args.rerank_topk, args.max_steps) < 1:
        parser.error(
            "--topk, --rerank-candidates, --rerank-topk, and --max-steps must be positive"
        )
    logging.basicConfig(level=logging.WARNING)
    print(
        answer_saved(args.answer_from)
        if args.answer_from is not None
        else run(
            args.method,
            args.dataset,
            args.start,
            args.records,
            RetrievalOptions(
                top_k=args.topk,
                rerank=args.rerank,
                rerank_candidate_k=args.rerank_candidates,
                rerank_top_k=args.rerank_topk,
                ircot=args.ircot,
                max_steps=args.max_steps,
            ),
            args.paper_data,
        )
    )


if __name__ == "__main__":
    # Adapters import benchmark's model classes. Use that same module for the CLI.
    from benchmark import main as cli

    cli()

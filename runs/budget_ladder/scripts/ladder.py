"""Budget ladder: the four methods at top 20/30/50/100/200 on the final500 questions (SPEC.md).

Usage (repo root):
  .venv-hipporag/bin/python runs/budget_ladder/scripts/ladder.py retrieve hipporag DATASET [--limit N] [--root DIR]
  .venv/bin/python runs/budget_ladder/scripts/ladder.py retrieve raptor DATASET [--limit N] [--root DIR]
  .venv/bin/python runs/budget_ladder/scripts/ladder.py build [--datasets D,..] [--k K,..] [--limit N] [--normal-cells] [--root DIR]
  .venv/bin/python runs/budget_ladder/scripts/ladder.py answer [--workers 2] [--k 100,50,200,20,30] [--cells DIR,..] [--root DIR]
  .venv/bin/python runs/budget_ladder/scripts/ladder.py bridge-build | bridge-compare

retrieve: one top-200 ranking per question with the method's own retrieval on its final500
  index (RAPTOR with RECRAG_RAPTOR_TOKEN_CAP=0; HippoRAG on an APFS clone of its index, so the
  final500 index and its reply cache are never written). Resumable: skips saved questions.
build: no model calls. Writes cells/<dataset>/<method>/k<k>/retrieval.jsonl for RAPTOR and
  HippoRAG (top k of the ranking) and Agentic Hybrid RAG (final500 repeat 1 items as sent, then
  Normal RAG top k of that k's repeat-1 run, skipping duplicates, to k items), plus
  registry.json (each cell's run folders; Normal RAG cells point at the existing runs) and
  checks.json. --normal-cells also writes Normal RAG cells. Use it for the real run: the Relay bridge showed Relay answers differ enough from saved direct-API answers that every side of this comparison must be answered through Relay.
answer: benchmark.answer_saved on each cell in SPEC order through Relay, resumable, --workers
  questions in flight; rewrites STATUS.md every minute; stops at 5 failed answers in one cell.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from benchmark import (
    QUESTION_ATTEMPTS,
    BaselineResult,
    FailedAttempt,
    RetrievedContext,
    SavedRetrieval,
    Settings,
    method_setup,
)
from cost import QuestionCost, measure, metering_builds

LADDER = ROOT / "runs/budget_ladder"
DATASETS_SPEC = "multihop_rag,hotpotqa,natural_questions"
METHODS_SPEC = "rag,graphrag,raptor,hipporag"
PASSAGE_LEVELS_SPEC = "20,30,50,100,200"
ANSWER_MODEL_SPEC = "gpt-6-luna"
DATASETS = DATASETS_SPEC.split(",")
METHODS = METHODS_SPEC.split(",")
K_ORDER = [100, 50, 200, 20, 30]
RANKING_K = 200
QUESTIONS_PER_DATASET = 500
REPEATS = 1
JUDGE = "skipped"
NORMAL_CELLS_SPEC = "enabled"
REUSE_EXISTING_ANSWERS_SPEC = "none"
RELAY_URL = "http://127.0.0.1:8317/v1"
ANSWER_API_SPEC = "http://127.0.0.1:8317/v1"
FAILED_ANSWERS_TO_STOP = 5
NORMAL_LABEL = {20: "B4_20", 30: "B4_30", 50: "B4", 100: "B4_100", 200: "B4_200"}


class Cell(BaseModel):
    dataset: str
    method: str
    k: int
    runs: list[str]
    new: str | None = None


class Registry(BaseModel):
    cells: list[Cell]


class Progress(BaseModel):
    answered: int
    failed: int
    total: int
    last_error: str


def loc(path: str | Path) -> Path:
    text = str(path)
    return ROOT / text[text.index("runs/"):]


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def read_jsonl(path: Path) -> list[SavedRetrieval]:
    if not path.exists():
        return []
    return [SavedRetrieval.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()]


def read_rows(run_dir: Path) -> list[SavedRetrieval]:
    return read_jsonl(run_dir / "retrieval.jsonl")


def final500_dirs(dataset: str, method: str) -> list[Path]:
    registry = json.loads((ROOT / "runs/final500/run_registry.json").read_text())
    return [loc(d) for d in registry[dataset][method]["1"]]


def final500_rows(dataset: str, method: str) -> list[SavedRetrieval]:
    return [row for d in final500_dirs(dataset, method) for row in read_rows(d)]


def normal_dirs(dataset: str, k: int) -> list[Path]:
    runs = json.loads((ROOT / "runs/judge_paper/runs.json").read_text())
    label = NORMAL_LABEL[k]
    labels = [label, f"{label}_infnull"] if dataset == "multihop_rag" else [f"{label}:{dataset}"]
    return [loc(d) for name in labels for d in runs[name]["1"]]


def ranking_path(root: Path, dataset: str, method: str) -> Path:
    return root / "retrieval" / dataset / f"{method}_top{RANKING_K}.jsonl"


def hipporag_clone(dataset: str, index_dir: Path) -> Path:
    clone = LADDER / "indexes" / f"{dataset}-hipporag" / index_dir.name
    if not clone.exists():
        clone.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-cR", str(index_dir), str(clone)], check=True)
        inherited = clone / "responses_cache"
        if inherited.exists():
            target = LADDER / "superseded" / f"inherited-{dataset}-responses_cache"
            suffix = 1
            while target.exists():
                target = LADDER / "superseded" / f"inherited-{dataset}-responses_cache-{suffix}"
                suffix += 1
            inherited.rename(target)
    return clone


def successful_ranking_rows(path: Path) -> list[SavedRetrieval]:
    rows: dict[str, SavedRetrieval] = {}
    for row in read_jsonl(path):
        if not row.retrieval_error:
            rows[row.record_id] = row
    return list(rows.values())


def search(method: str, pipeline, saved: SavedRetrieval, index_dir: Path) -> RetrievedContext:
    if method == "hipporag":
        from hipporag_retrieval import retrieve as retrieve_hippo

        return retrieve_hippo(pipeline=pipeline, documents=[], corpus_key=saved.corpus_sha256 or "",
                              indexed_corpora=set(), question=saved.question, top_k=RANKING_K)
    from raptor_retrieval import retrieve as retrieve_raptor

    return retrieve_raptor(documents=[], question=saved.question, index_dir=index_dir,
                           embeddings=pipeline.embeddings, llm=pipeline.llm, top_k=RANKING_K)


def retrieve(method: str, dataset: str, limit: int | None, root: Path) -> None:
    if method not in ("raptor", "hipporag"):
        raise ValueError("retrieve is for raptor and hipporag; Normal RAG and the agent reuse saved runs")
    base = final500_rows(dataset, method)[:limit]
    settings = Settings.model_validate_json((final500_dirs(dataset, method)[0] / "settings.json").read_text())
    index_dir = loc(base[0].index_dir)
    if method == "hipporag":
        patch_hipporag_memory()
        index_dir = hipporag_clone(dataset, index_dir)
    os.environ["RECRAG_RAPTOR_TOKEN_CAP"] = "0"
    load_dotenv(ROOT / ".env", override=True)
    relay_env()
    out = ranking_path(root, dataset, method)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {row.record_id for row in successful_ranking_rows(out)}
    with metering_builds(settings.pricing), method_setup(method)(settings, index_dir, dataset) as pipeline:
        for saved in base:
            if saved.record_id in done:
                continue
            started_at = datetime.now(UTC)
            failures: list[FailedAttempt] = []
            context: RetrievedContext | None = None
            with measure(settings.pricing) as cost:
                for _ in range(QUESTION_ATTEMPTS):
                    started = time.perf_counter()
                    try:
                        context = search(method, pipeline, saved, index_dir)
                        break
                    except Exception as exc:  # noqa: BLE001 - kept as a failed question, retried on resume
                        failures.append(FailedAttempt(error=repr(exc)[:500], seconds=time.perf_counter() - started))
            row = saved.model_copy(update={
                "retrieval": context or RetrievedContext(passages=[], scores=[], construction_seconds=0,
                                                         retrieval_seconds=0),
                "index_dir": index_dir,
                "question_cost": cost,
                "llm_usage": [],
                "reasoning_steps": [],
                "options": saved.options.model_copy(update={"top_k": RANKING_K}),
                "retrieval_error": failures[-1].error if context is None else None,
                "failed_attempts": failures,
                "started_at": started_at,
                "concurrency": 1,
            })
            with out.open("a") as file:
                file.write(row.model_dump_json() + "\n")
            print(f"{method} {dataset} {saved.record_id}: {len(row.retrieval.passages)} passages", flush=True)
    latest = {row.record_id: row for row in read_jsonl(out)}
    if len(latest) != len(base) or any(row.retrieval_error for row in latest.values()):
        raise SystemExit(f"{rel(out)}: {len(latest)}/{len(base)} questions, "
                         f"{sum(bool(r.retrieval_error) for r in latest.values())} failed; run again to resume")


def cell_dir(root: Path, dataset: str, method: str, k: int) -> Path:
    return root / "cells" / dataset / method / f"k{k}"


def write_cell(path: Path, settings_from: Path, rows: list[SavedRetrieval]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "settings.json").write_text((settings_from / "settings.json").read_text())
    text = "".join(row.model_dump_json() + "\n" for row in rows)
    retrieval = path / "retrieval.jsonl"
    if retrieval.exists() and retrieval.read_text() != text:
        raise RuntimeError(f"{rel(retrieval)} exists with other content; refusing to overwrite")
    retrieval.write_text(text)


def at_k(row: SavedRetrieval, passages: list[str], scores: list[float], k: int, tool: str) -> SavedRetrieval:
    return row.model_copy(update={
        "retrieval": row.retrieval.model_copy(update={"passages": passages, "scores": scores, "evidence": [],
                                                      "trace": [{"tool": tool}]}),
        "question_cost": QuestionCost(),
        "llm_usage": [],
        "options": row.options.model_copy(update={"top_k": k}),
    })


def agent_fill(agent: SavedRetrieval, normal: SavedRetrieval, k: int,
               extra: SavedRetrieval | None = None) -> SavedRetrieval:
    passages = list(agent.retrieval.passages)
    scores = [0.0] * len(passages)
    seen = set(passages)
    for pool in (normal, extra):
        if pool is None or len(passages) == k:
            continue
        for passage, score in zip(pool.retrieval.passages, pool.retrieval.scores, strict=True):
            if len(passages) == k:
                break
            if passage not in seen:
                passages.append(passage)
                scores.append(score)
                seen.add(passage)
    return at_k(agent, passages, scores, k, f"agent_r1_then_top{k}_fill")


def build(root: Path, datasets: list[str], ks: list[int], limit: int | None, normal_cells: bool) -> None:
    cells: list[Cell] = []
    checks: dict[str, dict[str, int]] = {}
    matched = loc("runs/selection/runs/matched/AGENT_FILL100_r1")
    matched_rows = {row.record_id: row for row in read_rows(matched)}
    for dataset in datasets:
        for method in ("raptor", "hipporag"):
            rows = successful_ranking_rows(ranking_path(root, dataset, method))
            if not rows:
                continue
            first = {row.record_id: row for row in final500_rows(dataset, method)}
            checks[f"{dataset}/{method}/top{RANKING_K}"] = {
                "questions": len(rows),
                "failed": sum(bool(r.retrieval_error) for r in rows),
                "fewer_than_200": sum(len(r.retrieval.passages) < RANKING_K for r in rows),
                "top10_same_order_as_final500_r1": sum(
                    r.retrieval.passages[:10] == first[r.record_id].retrieval.passages for r in rows),
                "top10_same_set_as_final500_r1": sum(
                    set(r.retrieval.passages[:10]) == set(first[r.record_id].retrieval.passages) for r in rows),
            }
            for k in ks:
                path = cell_dir(root, dataset, method, k)
                write_cell(path, final500_dirs(dataset, method)[0], [
                    at_k(r, r.retrieval.passages[:k], r.retrieval.scores[:k], k, f"{method}_top{k}") for r in rows])
                cells.append(Cell(dataset=dataset, method=method, k=k, runs=[rel(path)], new=rel(path)))
        agents = final500_rows(dataset, "graphrag")[:limit]
        deep = {row.record_id: row for d in normal_dirs(dataset, RANKING_K) for row in read_rows(d)}
        for k in ks:
            normal = {row.record_id: row for d in normal_dirs(dataset, k) for row in read_rows(d)}
            if normal_cells:
                path = cell_dir(root, dataset, "rag", k)
                write_cell(path, normal_dirs(dataset, k)[0], [
                    normal[a.record_id].model_copy(update={"question_cost": QuestionCost(), "llm_usage": []})
                    for a in agents])
                cells.append(Cell(dataset=dataset, method="rag", k=k, runs=[rel(path)], new=rel(path)))
            else:
                cells.append(Cell(dataset=dataset, method="rag", k=k, runs=[rel(d) for d in normal_dirs(dataset, k)]))
            built = [agent_fill(agent, normal[agent.record_id], k,
                                None if k == RANKING_K else deep.get(agent.record_id)) for agent in agents]
            reused: list[str] = []
            if dataset == "multihop_rag" and k == 100 and limit is None:
                same = [row for row in built if row.record_id in matched_rows
                        and matched_rows[row.record_id].retrieval.passages == row.retrieval.passages]
                checks["multihop_rag/graphrag/k100/AGENT_FILL100_r1"] = {
                    "questions": len(matched_rows), "identical_context": len(same)}
            checks[f"{dataset}/graphrag/k{k}"] = {
                "questions": len(built),
                "agent_failed": sum(bool(row.retrieval_error) for row in built),
                "fewer_than_k_items": sum(len(row.retrieval.passages) < k for row in built if not row.retrieval_error),
            }
            path = cell_dir(root, dataset, "graphrag", k)
            write_cell(path, final500_dirs(dataset, "graphrag")[0], built)
            cells.append(Cell(dataset=dataset, method="graphrag", k=k, runs=reused + [rel(path)], new=rel(path)))
    (root / "registry.json").write_text(Registry(cells=cells).model_dump_json(indent=1))
    (root / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))


def relay_env() -> None:
    os.environ["RECRAG_LLM_BASE_URL"] = RELAY_URL
    os.environ.pop("RECRAG_CHAT_BASE_URL", None)
    os.environ.pop("RECRAG_FORCED_ANSWER", None)
    if "RECRAG_LLM_API_KEY" not in os.environ:
        import yaml

        config = yaml.safe_load((Path.home() / ".relay/config.yaml").read_text())
        os.environ["RECRAG_LLM_API_KEY"] = config["access"]["api-keys"][0]
    os.environ["RECRAG_ANSWER_RESUME"] = "1"


def _replace_method(cls: type, name: str, replacements: list[tuple[str, str]]) -> None:
    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(getattr(cls, name)))
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"{cls.__name__}.{name}: expected source not found")
        source = source.replace(old, new)
    namespace: dict = {}
    exec(compile(source, inspect.getfile(cls), "exec"), vars(inspect.getmodule(cls)), namespace)
    setattr(cls, name, namespace[name])


def _load_data(self) -> None:
    import os

    import numpy as np
    import pandas as pd
    from hipporag.embedding_store import _validate_embeddings, logger

    sidecar = f"{self.filename}.f32.npy"
    if os.path.exists(self.filename):
        if os.path.exists(sidecar):
            df = pd.read_parquet(self.filename, columns=["hash_id", "content"])
            self.hash_ids = df["hash_id"].values.tolist()
            self.texts = df["content"].values.tolist()
            self.embeddings = np.load(sidecar, mmap_mode="r")
        else:
            df = pd.read_parquet(self.filename)
            self.hash_ids = df["hash_id"].values.tolist()
            self.texts = df["content"].values.tolist()
            self.embeddings = _validate_embeddings(df["embedding"].values.tolist(), len(self.hash_ids))
        if len(set(self.hash_ids)) != len(self.hash_ids):
            raise ValueError(f"Duplicate hash IDs found in {self.filename}.")
        if not len(self.hash_ids) == len(self.texts) == len(self.embeddings):
            raise ValueError(f"Embedding store columns have inconsistent lengths in {self.filename}.")
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_row = {
            h: {"hash_id": h, "content": t}
            for h, t in zip(self.hash_ids, self.texts)
        }
        self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
        self.text_to_hash_id = {self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}
        logger.info(f"Loaded {len(self.hash_ids)} records from {self.filename}")
    else:
        self.hash_ids = []
        self.texts = []
        self.embeddings = []
        self.hash_id_to_idx = {}
        self.hash_id_to_row = {}
        self.hash_id_to_text = {}
        self.text_to_hash_id = {}


def patch_hipporag_memory() -> None:
    from hipporag.embedding_store import EmbeddingStore
    from hipporag.HippoRAG import HippoRAG

    EmbeddingStore._load_data = _load_data
    _replace_method(EmbeddingStore, "get_embeddings", [
        ("embeddings = np.array(self.embeddings, dtype=dtype)[indices]",
         "base = self.embeddings if isinstance(self.embeddings, np.ndarray) "
         "else np.asarray(self.embeddings, dtype=dtype)"),
        ("return embeddings",
         "return base if len(indices) == len(base) and (indices == np.arange(len(base))).all() "
         "else base[indices]"),
    ])
    _replace_method(HippoRAG, "prepare_retrieval_objects", [
        (f"np.array(self.{store}_embedding_store.get_embeddings(self.{keys}_node_keys))",
         f"np.asarray(self.{store}_embedding_store.get_embeddings(self.{keys}_node_keys))")
        for store, keys in (("entity", "entity"), ("chunk", "passage"), ("fact", "fact"))
    ])


def progress_of(cell: Path) -> Progress:
    saved = read_rows(cell)
    upstream_failed = {row.record_id for row in saved if row.retrieval_error}
    results_path = cell / "results.jsonl"
    results = [BaselineResult.model_validate_json(line)
               for line in (results_path.read_text().splitlines() if results_path.exists() else []) if line.strip()]
    expected_ids = {row.record_id for row in saved}
    results = [r for r in results if r.record_id in expected_ids]
    failed = [r for r in results if not r.answer and r.record_id not in upstream_failed]
    answered_ids = {r.record_id for r in results if r.answer or r.record_id in upstream_failed}
    return Progress(
        answered=len(answered_ids),
        failed=len(failed),
        total=len(saved),
        last_error=(failed[-1].retrieval_error or "") if failed else "",
    )


def write_status(root: Path, stage: str, progress: str, error: str) -> None:
    (root / "STATUS.md").write_text(
        f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\n"
        f"updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def answer(root: Path, workers: int, ks: list[int], cell_paths: list[str] | None) -> None:
    from benchmark import answer_saved

    if os.environ.get("RECRAG_DIRECT_API") == "1":
        load_dotenv(ROOT / ".env", override=True)
        os.environ.pop("RECRAG_LLM_BASE_URL", None)
        os.environ.pop("RECRAG_CHAT_BASE_URL", None)
        os.environ["RECRAG_LLM_API_KEY"] = os.environ["OPENAI_API_KEY"]
        os.environ["RECRAG_ANSWER_RESUME"] = "1"
    else:
        relay_env()
    os.environ["RECRAG_ANSWER_WORKERS"] = str(workers)
    missing: list[str] = []
    if cell_paths:
        plan = [(root / p).resolve() for p in cell_paths]
    else:
        registry = Registry.model_validate_json((root / "registry.json").read_text())
        plan = [loc(cell.new) for k in ks for dataset in DATASETS for method in METHODS for cell in registry.cells
                if (cell.k, cell.dataset, cell.method) == (k, dataset, method) and cell.new]
        missing = [f"{d}/{m}/k{k}" for k in ks for d in DATASETS for m in METHODS
                   if not any((c.k, c.dataset, c.method) == (k, d, m) for c in registry.cells)]
    current: list[Path] = []
    stop = threading.Event()

    def summary() -> str:
        cells = [(path, progress_of(path)) for path in plan]
        return "; ".join(f"{rel(path)} {p.answered}/{p.total}" for path, p in cells) + (
            f"; not built yet: {', '.join(missing)}" if missing else "")

    def watch() -> None:
        while not stop.wait(60):
            if not current:
                continue
            progress = progress_of(current[0])
            if progress.failed >= FAILED_ANSWERS_TO_STOP:
                write_status(root, "failed", summary(),
                             f"{progress.failed} failed answers in {rel(current[0])}: {progress.last_error}")
                os._exit(1)
            write_status(root, "running", summary(), progress.last_error)

    threading.Thread(target=watch, daemon=True).start()
    write_status(root, "running", summary(), "")
    for path in plan:
        if progress_of(path).answered == progress_of(path).total:
            continue
        current[:] = [path]
        answer_saved(path / "retrieval.jsonl")
        progress = progress_of(path)
        if progress.answered != progress.total:
            stop.set()
            write_status(root, "failed", summary(),
                         f"{progress.total - progress.answered} unanswered in {rel(path)}: {progress.last_error}")
            raise SystemExit(1)
    stop.set()
    complete = all(progress_of(path).answered == progress_of(path).total for path in plan)
    write_status(root, "done" if complete and not missing and not cell_paths else "partial", summary(), "")


def validate(root: Path) -> None:
    registry = Registry.model_validate_json((root / "registry.json").read_text())
    expected = {(d, m, k) for d in DATASETS for m in METHODS for k in K_ORDER}
    found = {(c.dataset, c.method, c.k) for c in registry.cells}
    problems = []
    if found != expected:
        problems.append(f"cells {len(found)}/{len(expected)}; missing {sorted(expected - found)}")
    checks = json.loads((root / "checks.json").read_text())
    for dataset in DATASETS:
        for method in ("raptor", "hipporag"):
            key = f"{dataset}/{method}/top{RANKING_K}"
            check = checks.get(key, {})
            if check.get("questions") != QUESTIONS_PER_DATASET or check.get("failed"):
                problems.append(f"{key}: {check}")
            threshold = 450 if method == "raptor" else 50
            if check.get("top10_same_set_as_final500_r1", 0) < threshold:
                problems.append(f"{key}: top-10 set matches final500 in only {check.get('top10_same_set_as_final500_r1')}/500")
    for cell in registry.cells:
        rows = [row for path in cell.runs for row in read_rows(loc(path))]
        ids = [row.record_id for row in rows]
        name = f"{cell.dataset}/{cell.method}/k{cell.k}"
        if len(ids) != QUESTIONS_PER_DATASET or len(set(ids)) != len(ids):
            problems.append(f"{name}: {len(ids)} rows, {len(set(ids))} unique")
        failed = sum(bool(row.retrieval_error) for row in rows)
        if failed:
            problems.append(f"{name}: {failed} retrieval errors")
        short = [row for row in rows if len(row.retrieval.passages) < cell.k and not row.retrieval_error]
        if short and cell.method == "graphrag":
            pool = {row.record_id: len(set(row.retrieval.passages))
                    for d in normal_dirs(cell.dataset, RANKING_K) for row in read_rows(d)}
            short = [row for row in short
                     if len(row.retrieval.passages) != min(cell.k, pool.get(row.record_id, 0))]
        if short:
            problems.append(f"{name}: {len(short)} rows with fewer than {cell.k} passages")
    for dataset in DATASETS:
        reference: set[str] | None = None
        reference_name = ""
        for cell in sorted((c for c in registry.cells if c.dataset == dataset), key=lambda c: (c.method, c.k)):
            rows = [row for path in cell.runs for row in read_rows(loc(path))]
            ids = {row.record_id for row in rows}
            name = f"{cell.dataset}/{cell.method}/k{cell.k}"
            if reference is None:
                reference = ids
                reference_name = name
            elif ids != reference:
                problems.append(f"{name}: question ids differ from {reference_name}")
    report = {"cells": len(found), "problems": problems}
    (root / "validation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if problems:
        raise SystemExit(1)


def summarize(root: Path) -> None:
    registry = Registry.model_validate_json((root / "registry.json").read_text())
    summary: dict[str, dict[str, dict[str, dict]]] = {}
    for cell in registry.cells:
        rows = [r for path in cell.runs for r in results_of([loc(path)]).values()]
        by_type: dict[str, list[BaselineResult]] = {}
        for row in rows:
            by_type.setdefault(row.question_type or "all", []).append(row)
        types = {}
        for question_type, group in sorted(by_type.items()):
            exact = [r.exact_match for r in group if r.exact_match is not None]
            overlap = [r.overlap_accuracy for r in group if r.overlap_accuracy is not None]
            costs = [r.list_question_cost_usd for r in group if r.list_question_cost_usd is not None]
            tokens = [sum(u.total_tokens for u in r.llm_usage) for r in group]
            types[question_type] = {
                "questions": len(group),
                "answered": sum(bool(r.answer) for r in group),
                "answer_failures": sum(not r.answer and not r.retrieval_error for r in group),
                "exact_match": round(100 * sum(exact) / len(exact), 1) if exact else None,
                "overlap_accuracy": round(100 * sum(overlap) / len(overlap), 1) if overlap else None,
                "mean_list_usd_per_1000": round(1000 * sum(costs) / len(costs), 2) if costs else None,
                "mean_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
            }
        summary.setdefault(cell.dataset, {}).setdefault(cell.method, {})[f"k{cell.k}"] = types
    out = root / "summary.json"
    out.write_text(json.dumps(summary, indent=1))
    for dataset in DATASETS:
        for method in METHODS:
            line = [f"{dataset}/{method}"]
            for k in K_ORDER:
                types = summary.get(dataset, {}).get(method, {}).get(f"k{k}", {})
                values = [str(types[t].get("exact_match")) for t in sorted(types)]
                line.append(f"k{k}:" + "/".join(values))
            print(" ".join(line))
    print("SUMMARY", out)


def bridge_build(root: Path) -> None:
    top10 = [row for row in final500_rows("multihop_rag", "rag")
             if row.question_type in ("comparison_query", "temporal_query")]
    top100_dir = normal_dirs("multihop_rag", 100)[0]
    top100 = read_rows(top100_dir)
    if not len(top10) == len(top100) == 250 or {r.record_id for r in top10} != {r.record_id for r in top100}:
        raise RuntimeError("bridge questions differ from the 250 comparison + temporal questions")
    for name, rows, settings_from in (("rag_top10", top10, final500_dirs("multihop_rag", "rag")[0]),
                                      ("rag_top100", top100, top100_dir)):
        write_cell(root / "bridge" / name, settings_from, [
            row.model_copy(update={"question_cost": QuestionCost(), "llm_usage": []}) for row in rows])
        print("bridge cell:", rel(root / "bridge" / name), len(rows), "questions")


def results_of(dirs: list[Path]) -> dict[str, BaselineResult]:
    return {r.record_id: r for d in dirs for r in map(
        BaselineResult.model_validate_json, (d / "results.jsonl").read_text().splitlines())}


def bridge_compare(root: Path) -> None:
    from evals.qa_metrics import normalize_answer

    report: dict[str, dict[str, int]] = {}
    for name, dirs in (("rag_top10", final500_dirs("multihop_rag", "rag")),
                       ("rag_top100", normal_dirs("multihop_rag", 100))):
        relay = results_of([root / "bridge" / name])
        api = results_of(dirs)
        both = [q for q in relay if q in api]
        report[name] = {
            "questions": len(both),
            "same_answer": sum(normalize_answer(relay[q].answer) == normalize_answer(api[q].answer) for q in both),
            "exact_match_relay": int(sum(relay[q].exact_match or 0 for q in both)),
            "exact_match_api": int(sum(api[q].exact_match or 0 for q in both)),
        }
    (root / "bridge" / "agreement.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["retrieve", "build", "validate", "answer", "summarize", "bridge-build", "bridge-compare"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--root", type=Path, default=LADDER)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--k", default=",".join(map(str, K_ORDER)))
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--normal-cells", action="store_true")
    parser.add_argument("--cells", help="comma-separated cell folders under --root, answered in this order")
    args = parser.parse_args()
    root = args.root.resolve()
    ks = [int(k) for k in args.k.split(",")]
    if args.command == "retrieve":
        retrieve(args.args[0], args.args[1], args.limit, root)
    elif args.command == "build":
        build(root, args.datasets.split(","), ks, args.limit, args.normal_cells)
    elif args.command == "validate":
        validate(root)
    elif args.command == "answer":
        answer(root, args.workers, ks, args.cells.split(",") if args.cells else None)
    elif args.command == "summarize":
        summarize(root)
    elif args.command == "bridge-build":
        bridge_build(root)
    else:
        bridge_compare(root)


if __name__ == "__main__":
    main()

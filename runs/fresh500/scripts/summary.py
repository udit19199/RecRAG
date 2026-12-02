"""Build the 1000-question MultiHop-RAG summary for fresh500."""

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/fresh500/scripts"))

from dataset import load_multihop_rag_record  # noqa: E402
from score_answers_fresh import load_verdicts, right  # noqa: E402

FRESH = ROOT / "runs/fresh500"
BUDGET = ROOT / "runs/budget_ladder/cells/multihop_rag"
OUT = FRESH / "SUMMARY.md"
TYPES = ["comparison_query", "temporal_query", "inference_query", "null_query"]
TYPE_LABELS = {
    "comparison_query": "comparison",
    "temporal_query": "temporal",
    "inference_query": "inference",
    "null_query": "null",
}
METHODS = ["rag", "graphrag", "raptor", "hipporag"]
METHOD_LABELS = {
    "rag": "Normal RAG",
    "graphrag": "Agentic Hybrid RAG",
    "raptor": "RAPTOR",
    "hipporag": "HippoRAG",
}
MEASURES = ["Answered right", "Gold facts ≥50%", "Gold facts ≥75%", "Gold facts 100%"]
LEVELS = [10, 20, 50, 100]



def write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text)
    temporary.replace(path)

def ids_and_types(path: Path, key: str):
    ids = json.loads(path.read_text())["multihop_rag"][key]
    by_type = {kind: set() for kind in TYPES}
    for index in ids:
        record = load_multihop_rag_record(index)
        by_type[record.question_type].add(record.id)
    return by_type


EARLIER = ids_and_types(ROOT / "runs/final500/questions.json", "all500")
NEW = ids_and_types(FRESH / "questions.json", "new500")
ID_TYPE = {
    record_id: kind
    for epoch in (EARLIER, NEW)
    for kind, ids in epoch.items()
    for record_id in ids
}


def empty_series():
    return defaultdict(lambda: defaultdict(dict))


def add_portion(series, measure, row, kind, epoch, count, complete=True):
    series[measure][(row, kind)][epoch] = {"count": count, "complete": complete}


def missing_portion(series, measure, row, kind, epoch):
    series[measure][(row, kind)][epoch] = {"count": 0, "complete": False}


def answer_portions_from_rows(rows, expected: dict[str, set[str]], verdicts: dict[str, bool]):
    by_type = {kind: {} for kind in TYPES}
    missing_verdict = set()
    for row in rows:
        kind = row.get("question_type") or ID_TYPE.get(row["record_id"])
        if kind not in by_type:
            continue
        try:
            value = right(row, verdicts)
        except (KeyError, TypeError, json.JSONDecodeError):
            missing_verdict.add(kind)
            value = False
        by_type[kind][row["record_id"]] = value
    portions = {}
    for kind, wanted in expected.items():
        if not wanted:
            continue
        got = by_type[kind]
        complete = set(got) == wanted and kind not in missing_verdict
        portions[kind] = (sum(got.values()), complete)
    return portions


def iter_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def answer_portions(run_dir: Path, expected: dict[str, set[str]], verdicts: dict[str, bool]):
    path = run_dir / "results.jsonl"
    if not path.exists():
        return None
    return answer_portions_from_rows(iter_jsonl(path), expected, verdicts)


def read_fact_rows():
    rows = []
    for path in [FRESH / "judge/per_question.jsonl", ROOT / "runs/nograph/judge/per_question.jsonl"]:
        if path.exists():
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return rows


def fact_portions(run_name: str, expected: dict[str, set[str]], rows: list[dict]):
    wanted_rows = [row for row in rows if row["run"] == run_name]
    portions = {}
    for kind in TYPES[:-1]:
        ids = {row["record_id"]: row["share"] for row in wanted_rows if row["question_type"] == kind}
        if kind not in expected or not expected[kind]:
            continue
        complete = set(ids) == expected[kind]
        portions[kind] = (
            {
                "Gold facts ≥50%": sum(share >= 0.5 - 1e-9 for share in ids.values()),
                "Gold facts ≥75%": sum(share >= 0.75 - 1e-9 for share in ids.values()),
                "Gold facts 100%": sum(share >= 1 - 1e-9 for share in ids.values()),
            },
            complete,
        )
    return portions


def add_answer_portions(series, portions, row, epoch):
    for kind in TYPES:
        if portions and kind in portions:
            count, complete = portions[kind]
            add_portion(series, "Answered right", row, kind, epoch, count, complete)
        elif kind in (EARLIER if epoch == "earlier" else NEW):
            missing_portion(series, "Answered right", row, kind, epoch)


def add_fact_portions(series, portions, row, epoch):
    for kind in TYPES[:-1]:
        if portions and kind in portions:
            counts, complete = portions[kind]
            for measure in MEASURES[1:]:
                add_portion(series, measure, row, kind, epoch, counts[measure], complete)
        else:
            for measure in MEASURES[1:]:
                missing_portion(series, measure, row, kind, epoch)


def add_final500(series):
    report = json.loads((ROOT / "runs/final500/report.json").read_text())["multihop_rag"]["types"]
    for kind in TYPES:
        measures = report[kind]["measures"]
        for method in METHODS:
            row = f"{METHOD_LABELS[method]} K=10"
            for measure in MEASURES:
                if measure not in measures or method not in measures[measure]["methods"]:
                    continue
                count = measures[measure]["methods"][method]["per_repeat"][0]
                add_portion(series, measure, row, kind, "earlier", count, True)


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def build_series():
    series = empty_series()
    verdicts = load_verdicts()
    fact_rows = read_fact_rows()
    add_final500(series)

    for method in METHODS:
        label = METHOD_LABELS[method]
        for k in LEVELS:
            row = f"{label} K={k}"
            fresh_dir = FRESH / "cells/multihop_rag" / method / f"k{k}"
            add_answer_portions(series, answer_portions(fresh_dir, NEW, verdicts), row, "new")
            fresh_facts = fact_portions(rel(fresh_dir), NEW, fact_rows)
            add_fact_portions(series, fresh_facts, row, "new")

            if k == 10:
                continue  # earlier K=10 came from final500 repeat 1 above
            earlier_answer_dir = BUDGET / method / f"k{k}"
            add_answer_portions(series, answer_portions(earlier_answer_dir, EARLIER, verdicts), row, "earlier")
            earlier_fact_dir = BUDGET / method / f"k{k}"
            earlier_facts = fact_portions(rel(earlier_fact_dir), EARLIER, fact_rows)
            add_fact_portions(series, earlier_facts, row, "earlier")

    row = "Agentic Hybrid RAG graph-off"
    # Earlier comparison and temporal: runs/nograph repeat 1 (two run folders, one per type).
    registry = json.loads((ROOT / "runs/nograph/run_registry.json").read_text())["1"]
    nograph_paths = [Path(run) / "results.jsonl" for run in registry]
    nograph_answer_rows = (
        row
        for path in nograph_paths
        if path.exists()
        for row in iter_jsonl(path)
    )
    portions = answer_portions_from_rows(nograph_answer_rows, EARLIER, verdicts)
    for kind in ["comparison_query", "temporal_query"]:
        if portions and kind in portions:
            count, complete = portions[kind]
            add_portion(series, "Answered right", row, kind, "earlier", count, complete)
        else:
            missing_portion(series, "Answered right", row, kind, "earlier")
    nograph_fact_rows = [r for r in fact_rows if Path(r["run"]).name in {Path(p).name for p in registry}]
    # The two repeat-1 folders carry one type each; evaluate them together.
    merged = []
    for kind in ["comparison_query", "temporal_query"]:
        merged.extend(r for r in nograph_fact_rows if r["question_type"] == kind)
    merged_path = "runs/nograph/repeat1"
    for r in merged:
        r["run"] = merged_path
    portions = fact_portions(merged_path, EARLIER, merged)
    for kind in ["comparison_query", "temporal_query"]:
        if portions and kind in portions:
            counts, complete = portions[kind]
            for measure in MEASURES[1:]:
                add_portion(series, measure, row, kind, "earlier", counts[measure], complete)
        else:
            for measure in MEASURES[1:]:
                missing_portion(series, measure, row, kind, "earlier")

    # Earlier inference and null, plus all new graph-off questions, come from slice 4's cells.
    earlier250_dir = FRESH / "cells/multihop_rag/graphrag_nograph/earlier250"
    new500_dir = FRESH / "cells/multihop_rag/graphrag_nograph/new500"
    earlier250_expected = {kind: EARLIER[kind] for kind in ["inference_query", "null_query"]}
    portions = answer_portions(earlier250_dir, earlier250_expected, verdicts)
    for kind in ["inference_query", "null_query"]:
        if portions and kind in portions:
            count, complete = portions[kind]
            add_portion(series, "Answered right", row, kind, "earlier", count, complete)
        else:
            missing_portion(series, "Answered right", row, kind, "earlier")
    portions = answer_portions(new500_dir, NEW, verdicts)
    add_answer_portions(series, portions, row, "new")

    earlier_facts = fact_portions(rel(earlier250_dir), EARLIER, fact_rows)
    for kind in ["inference_query"]:
        if earlier_facts and kind in earlier_facts:
            counts, complete = earlier_facts[kind]
            for measure in MEASURES[1:]:
                add_portion(series, measure, row, kind, "earlier", counts[measure], complete)
        else:
            for measure in MEASURES[1:]:
                missing_portion(series, measure, row, kind, "earlier")
    new_facts = fact_portions(rel(new500_dir), NEW, fact_rows)
    add_fact_portions(series, new_facts, row, "new")
    return series


def cell_value(parts):
    earlier = parts.get("earlier")
    new = parts.get("new")
    if not earlier or not new or not earlier["complete"] or not new["complete"]:
        return "missing"
    return f"{100 * (earlier['count'] + new['count']) / 250:.1f}"


def type_table(series, measure, kind):
    lines = [
        f"### {measure}, {TYPE_LABELS[kind]} questions",
        "",
        "| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |",
        "|---|---:|---:|---:|---:|",
    ]
    for level in LEVELS:
        values = []
        for method in METHODS:
            row = f"{METHOD_LABELS[method]} K={level}"
            values.append(cell_value(series[measure].get((row, kind), {})))
        lines.append(f"| K={level} | " + " | ".join(values) + " |")
    values = []
    for method in METHODS:
        if method == "graphrag":
            values.append(cell_value(series[measure].get(("Agentic Hybrid RAG graph-off", kind), {})))
        else:
            values.append("—")
    lines.append("| agent graph-off | " + " | ".join(values) + " |")
    lines.append("")
    return lines


def main():
    series = build_series()
    lines = [
        "# Fresh 500: 1000-question MultiHop-RAG summary",
        "",
        "Every number is the percent of 250 questions of that type: 125 from the earlier 500 and 125 from the new 500. `missing` means at least one of those two halves is incomplete or not yet judged. Null questions have no gold facts, so they have no retrieval numbers.",
        "",
        "## Where the numbers come from",
        "",
        "- Earlier 500, K=10 and the agent's normal 10-passage cell: `runs/final500/report.json`, repeat 1.",
        "- Earlier 500, K=20: `runs/budget_ladder/cells/multihop_rag/*/k20`, kept as they are under the 2 Dec decision.",
        "- Earlier 500, K=50 and K=100: `runs/budget_ladder/cells/multihop_rag/*/k50` and `k100`. These earlier K=20/50/100 retrieval rows come from the budget ladder; the new K rows come from separate searches at each K.",
        "- New 500, every K: `runs/fresh500/cells/multihop_rag/*/k10`, `k20`, `k50` and `k100`. New answering is reasoning effort medium; rows already answered at Relay high before that decision stay in those cells.",
        "- Agent graph-off: `runs/nograph` repeat 1 for earlier comparison and temporal questions; slice 6's `graphrag_nograph/earlier250` for earlier inference and null questions; slice 6's `graphrag_nograph/new500` for the new 500.",
        "- Answer judging: exact match first, then Claude Haiku answer verdicts. Gold facts use the frozen Claude Haiku claims and quote-checked fact verdicts. Row-level high/medium answer counts are recorded in `runs/fresh500/status/slice*.md`.",
        "",
    ]
    for measure in MEASURES:
        lines.extend(["", f"## {measure}", ""])
        for kind in TYPES:
            if measure != "Answered right" and kind == "null_query":
                continue
            lines.extend(type_table(series, measure, kind))
    write_text_atomic(OUT, "\n".join(lines))
    print(OUT)


if __name__ == "__main__":
    main()

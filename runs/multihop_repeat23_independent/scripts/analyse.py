"""Repeat results and retrieval noise for the independent MultiHop-RAG repeat run.

Usage (repo root): .venv/bin/python runs/multihop_repeat23_independent/scripts/analyse.py
Writes analysis.json and SUMMARY.md in runs/multihop_repeat23_independent. No model calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/scripts"))
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))

from common import RUN, cell, questions  # noqa: E402
from compact_results import is_no_answer_gold, verdicts  # noqa: E402
from evals.subagent_judge import answer_key  # noqa: E402

R = ROOT / "runs"
METHODS = {"rag": "Normal RAG", "graphrag": "Agentic Hybrid RAG", "raptor": "RAPTOR", "hipporag": "HippoRAG 2"}
TYPES = ["comparison_query", "temporal_query", "inference_query", "null_query"]
LEVELS = {"gold_facts_ge50": 0.5, "gold_facts_ge75": 0.75, "gold_facts_100": 1.0}
MEASURES = ["answered_right", *LEVELS]
FRESH = R / "fresh500/cells/multihop_rag"
BUDGET = R / "budget_ladder/cells/multihop_rag"
REG = json.loads((R / "final500/run_registry.json").read_text())["multihop_rag"]
SEL = json.loads((R / "judge_paper/runs.json").read_text())
GENERAL, NO_ANSWER = verdicts()


def loc(text: str) -> Path:
    return ROOT / text[text.index("runs/"):]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def per_question(path: Path) -> list[dict]:
    return read(path)


FACTS = {
    "fresh500": per_question(R / "fresh500/judge/per_question.jsonl"),
    "final500": per_question(R / "final500/judge/per_question.jsonl"),
    "judge_paper": per_question(R / "judge_paper/per_question.jsonl"),
    "fill": per_question(R / "budget_ladder/judge/gaps-agent-fill100/per_question.jsonl"),
}


def rel(text: str | Path) -> str:
    text = str(text)
    return text[text.index("runs/"):]


def shares(file: str, runs: set[str], rep: str | None = None, label: str | None = None) -> dict[str, float]:
    out = {}
    for row in FACTS[file]:
        if rel(row["run"]) not in runs or (rep and row.get("rep") != rep) or (label and row.get("label") != label):
            continue
        if file == "final500" and row.get("dataset") != "multihop_rag":
            continue
        if row.get("facts"):
            out[row["record_id"]] = sum(f["found"] for f in row["facts"]) / len(row["facts"])
    return out


def answers(dirs: list[Path]) -> dict[str, bool | None]:
    out = {}
    for folder in dirs:
        for row in read(folder / "results.jsonl"):
            answer = row.get("answer") or ""
            if not answer.strip():
                out[row["record_id"]] = False
                continue
            store = NO_ANSWER if is_no_answer_gold(row.get("expected_answers") or []) else GENERAL
            out[row["record_id"]] = store.get(answer_key(row["question"], answer))
    return out


def source(dirs: list[Path], facts: dict[str, float], label: str) -> dict:
    return {"label": label, "answers": answers(dirs), "facts": facts}


def run_cell(path: Path, label: str) -> dict:
    return source([path], shares("fresh500", {rel(path)}), label)


def earlier_k10(method: str, rep: str) -> dict:
    dirs = [loc(d) for d in REG[method][rep]]
    return source(dirs, shares("final500", {rel(d) for d in dirs}, rep=rep),
                  f"runs/final500/run_registry.json {method} repeat {rep}")


def selection(key: str, rep: str) -> dict:
    dirs = [loc(d) for d in SEL[key][rep]]
    if key == "B4_100":
        facts = shares("judge_paper", {rel(d) for d in dirs}, rep=rep, label=key)
    else:
        facts = shares("fill", {rel(d) for d in dirs})
    return source(dirs, facts, f"runs/judge_paper/runs.json {key} repeat {rep}")


def repeats(half: str, method: str, k: int, qtype: str) -> tuple[list[dict], str]:
    """Three repeat sources for one half, and a note on where they come from."""
    if half == "new":
        first = run_cell(FRESH / method / f"k{k}", rel(FRESH / method / f"k{k}"))
        rest = [run_cell(cell("new500", method, k, r), rel(cell("new500", method, k, r))) for r in (2, 3)]
        return [first, *rest], "r1 fresh500 cell; r2/r3 this run"
    if k == 10:
        return [earlier_k10(method, r) for r in "123"], "earlier half: all three repeats from final500 (not this run)"
    if method in {"rag", "graphrag"} and qtype in {"comparison_query", "temporal_query"}:
        key = "B4_100" if method == "rag" else "AGENT_FILL100"
        note = "earlier half: all three repeats from runs/selection " + key + " (not this run)"
        if method == "graphrag":
            note += "; every repeat's fill comes from B4_100 repeat 1, so only the agent's picks vary"
        return [selection(key, r) for r in "123"], note
    first = run_cell(BUDGET / method / "k100", rel(BUDGET / method / "k100"))
    rest = [run_cell(cell("earlier500", method, 100, r), rel(cell("earlier500", method, 100, r))) for r in (2, 3)]
    return [first, *rest], "earlier half: r1 budget_ladder cell; r2/r3 this run"


def pct(count: int, n: int) -> float:
    return round(100 * count / n, 1)


def score(ids: list[str], sources: list[dict], measure: str) -> dict:
    if measure == "answered_right":
        if any(sources[r]["answers"].get(i) is None for r in range(3) for i in ids):
            have = min(sum(src["answers"].get(i) is not None for i in ids) for src in sources)
            return {"status": "missing", "reason": f"judged answers for {have} of {len(ids)} questions in the weakest repeat"}
        counts = [sum(bool(src["answers"][i]) for i in ids) for src in sources]
    else:
        if any(i not in src["facts"] for src in sources for i in ids):
            have = min(sum(i in src["facts"] for i in ids) for src in sources)
            return {"status": "missing", "reason": f"fact verdicts for {have} of {len(ids)} questions in the weakest repeat"}
        counts = [sum(src["facts"][i] >= LEVELS[measure] - 1e-9 for i in ids) for src in sources]
    vals = [pct(c, len(ids)) for c in counts]
    return {"status": "ok", "n": len(ids), "counts": counts, "r1": vals[0], "r2": vals[1], "r3": vals[2],
            "mean": round(mean(vals), 1), "min": min(vals), "max": max(vals)}


def retrieval(path: Path) -> dict[str, list[str]]:
    return {r["record_id"]: r["retrieval"]["passages"] for r in read(path / "retrieval.jsonl")}


def noise(a: dict[str, list[str]], b: dict[str, list[str]], ids: list[str]) -> dict:
    ids = [i for i in ids if i in a and i in b]
    same_list = sum(a[i] == b[i] for i in ids)
    same_set = sum(set(a[i]) == set(b[i]) for i in ids)
    jac = [len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) if a[i] or b[i] else 1.0 for i in ids]
    rank = [sum(x == y for x, y in zip(a[i], b[i])) / max(len(a[i]), len(b[i]), 1) for i in ids]
    return {"n": len(ids), "exact_list": pct(same_list, len(ids)), "exact_set": pct(same_set, len(ids)),
            "mean_jaccard": round(mean(jac), 3), "mean_same_rank": round(mean(rank), 3)}


def main() -> None:
    new, old = questions()
    new_ids = {f"multihop-rag-{i}" for i in new}
    old_ids = {f"multihop-rag-{i}" for i in old}
    qtype = {}
    for path in (FRESH / "rag/k10", BUDGET / "rag/k100"):
        for row in read(path / "results.jsonl"):
            qtype[row["record_id"]] = row["question_type"]
    rows, half_rows = [], []
    for k in (10, 100):
        for method, label in METHODS.items():
            for t in TYPES:
                ids = {h: sorted(i for i in (new_ids if h == "new" else old_ids) if qtype[i] == t) for h in ("earlier", "new")}
                parts = {h: repeats(h, method, k, t) for h in ids}
                combined = [{"answers": {**parts["earlier"][0][r]["answers"], **parts["new"][0][r]["answers"]},
                             "facts": {**parts["earlier"][0][r]["facts"], **parts["new"][0][r]["facts"]}} for r in range(3)]
                notes = [parts["earlier"][1], parts["new"][1]]
                if method == "graphrag" and k == 100:
                    notes.append("Agentic Hybrid RAG at 100 = that repeat's agent picks (10) filled with Normal RAG's top 100, not a 100-passage agent search")
                for measure in MEASURES:
                    if t == "null_query" and measure != "answered_right":
                        continue
                    base = {"passages": k, "method": label, "type": t.replace("_query", ""), "measure": measure}
                    rows.append({**base, "questions": "1000 (both halves)",
                                 **score(ids["earlier"] + ids["new"], combined, measure),
                                 "sources": {h: [s["label"] for s in parts[h][0]] for h in ids}, "notes": notes})
                    for h in ids:
                        half_rows.append({**base, "half": h, **score(ids[h], parts[h][0], measure), "note": parts[h][1]})

    noise_rows = []
    for k in (10, 100):
        for method, label in METHODS.items():
            cells = {}
            for half, r1 in (("new500", FRESH / method / f"k{k}"), ("earlier500", BUDGET / method / f"k{k}")):
                if not cell(half, method, k, 2).exists():
                    continue
                cells[half] = [retrieval(r1), retrieval(cell(half, method, k, 2)), retrieval(cell(half, method, k, 3))]
            for t in TYPES:
                for pair, (x, y) in {"r2_vs_r3": (1, 2), "r1_vs_r2": (0, 1), "r1_vs_r3": (0, 2)}.items():
                    a, b = {}, {}
                    for half, reps in cells.items():
                        keep = {i for i in reps[1] if qtype[i] == t}
                        a.update({i: p for i, p in reps[x].items() if i in keep})
                        b.update({i: p for i, p in reps[y].items() if i in keep})
                    ids = sorted(set(a) & set(b))
                    if not ids:
                        continue
                    halves = sorted(h for h, reps in cells.items() if any(qtype[i] == t for i in reps[1]))
                    noise_rows.append({"passages": k, "method": label, "type": t.replace("_query", ""), "pair": pair,
                                       "halves": halves, **noise(a, b, ids)})

    (RUN / "analysis.json").write_text(json.dumps(
        {"rules": "split by question type, never pooled; answered right uses the general Haiku verdict, or the "
                  "no_answer_gold verdict when the only gold answer is 'Insufficient information.'; gold facts found "
                  "= facts[].found; percentages of the questions in the row",
         "results_1000": rows, "results_by_half": half_rows, "retrieval_noise": noise_rows}, indent=1) + "\n")
    write_summary(rows, noise_rows)
    print(f"results rows {len(rows)}, half rows {len(half_rows)}, noise rows {len(noise_rows)}; "
          f"missing {sum(r['status'] != 'ok' for r in rows)}")


def fmt(row: dict) -> str:
    if row["status"] != "ok":
        return "missing"
    spread = f" ({row['min']}–{row['max']})"
    return f"{row['mean']}{spread}"


def write_summary(rows: list[dict], noise_rows: list[dict]) -> None:
    lines = [
        "# Independent repeats, MultiHop-RAG 10 and 100 passages",
        "",
        "What this is: two more runs (repeats 2 and 3) of every MultiHop-RAG cell at 10 and 100 passages,",
        "each with its own fresh retrieval, answered by gpt-6-luna at medium reasoning effort and marked by",
        "Claude Haiku. With repeat 1 from the earlier runs, every cell below has three repeats.",
        "Validation: `validation.json` (24 cells, 9,500 new retrieval rows, 11,000 answers, none empty).",
        "Repair: RAPTOR at 100 first kept only 14-23 items per question in repeats 2 and 3 (a 3,500-token cap",
        "left on); those four cells were retrieved, answered and judged again with the cap off.",
        "",
        "How to read: each cell is the average of 3 repeats, with the lowest and highest repeat in brackets.",
        "Answered right is the Claude Haiku answer verdict; a null question (gold answer \"Insufficient",
        "information.\") uses the no-answer guide verdicts. Gold facts found counts a question when at",
        "least that share of its gold facts is in the passages. Null questions have no gold facts.",
        "Each type has 250 questions (125 from each half of the 1,000).",
        "",
        "Where the three repeats come from:",
        "- New 500, all methods, 10 and 100: repeat 1 is the fresh500 cell; repeats 2 and 3 are this run.",
        "- Earlier 500 at 10: all three repeats are final500 (`runs/final500/run_registry.json`), not this run.",
        "- Earlier 500 at 100, RAPTOR and HippoRAG 2, and Normal RAG / Agentic Hybrid RAG on inference",
        "  and null: repeat 1 is the budget_ladder cell; repeats 2 and 3 are this run.",
        "- Earlier 500 at 100, Normal RAG and Agentic Hybrid RAG on comparison and temporal: this run did",
        "  not repeat them. All three repeats come from `runs/selection` (Normal RAG `B4_100`, agent",
        "  `AGENT_FILL100`). In `AGENT_FILL100` every repeat is filled from `B4_100` repeat 1, so on that",
        "  half only the agent's picks vary between repeats.",
        "- Agentic Hybrid RAG at 100 is not an agent that searched for 100 passages. It is that repeat's",
        "  agent picks (10 passages from a live agent run) filled up to 100 with that repeat's Normal RAG",
        "  top 100.",
        "",
    ]
    for measure, title in (("answered_right", "Answered right (%)"), ("gold_facts_ge50", "Gold facts found ≥50% (%)"),
                           ("gold_facts_ge75", "Gold facts found ≥75% (%)"), ("gold_facts_100", "Gold facts found 100% (%)")):
        lines += [f"## {title}", ""]
        types = TYPES if measure == "answered_right" else TYPES[:3]
        lines += ["| Passages | Method | " + " | ".join(t.replace("_query", "") for t in types) + " |",
                  "|---|---|" + "---|" * len(types)]
        for k in (10, 100):
            for label in METHODS.values():
                cells = [next(r for r in rows if r["passages"] == k and r["method"] == label and r["measure"] == measure
                              and r["type"] == t.replace("_query", "")) for t in types]
                lines.append(f"| {k} | {label} | " + " | ".join(fmt(c) for c in cells) + " |")
        lines.append("")
    missing = [r for r in rows if r["status"] != "ok"]
    lines += ["Missing cells: " + ("none." if not missing else "; ".join(
        f"{r['passages']} {r['method']} {r['type']} {r['measure']}: {r['reason']}" for r in missing)), ""]
    lines += [
        "## Retrieval noise between repeats 2 and 3",
        "",
        "Both repeats searched again from scratch. Exact list: same passages in the same order. Exact set:",
        "same passages in any order. Jaccard: shared passages divided by all passages named by either repeat,",
        "averaged over questions. Same rank: share of positions holding the same passage in both repeats.",
        "Questions: 250 per type where both halves were repeated, 125 where only the new half was.",
        "",
        "| Passages | Method | Type | Questions | Exact list % | Exact set % | Mean Jaccard | Mean same rank |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in noise_rows:
        if r["pair"] == "r2_vs_r3":
            lines.append(f"| {r['passages']} | {r['method']} | {r['type']} | {r['n']} | {r['exact_list']} | "
                         f"{r['exact_set']} | {r['mean_jaccard']} | {r['mean_same_rank']} |")
    lines += [
        "",
        "Agentic Hybrid RAG at 100 inherits both sources of noise: the agent's picks and the Normal RAG fill.",
        "Repeat 1 against repeats 2 and 3 is in `analysis.json` (`retrieval_noise`, pairs `r1_vs_r2`, `r1_vs_r3`).",
        "",
        "Files: `scripts/validate.py` → `validation.json`; `scripts/analyse.py` → `analysis.json` and this file;",
        "`scripts/export_no_answer.py` queued the 19 null-question answers that lacked a no-answer verdict.",
        "",
    ]
    (RUN / "SUMMARY.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

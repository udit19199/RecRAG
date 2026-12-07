"""Every number the RecRAG paper needs, recomputed from the committed run data.

Measures (AGENTS.md "Reporting results", runs/RESULTS.md):
- answered right: the Claude Haiku answer verdict for every row; a row with no output is wrong;
  a gold "No answer" (NQ) or "Insufficient information." (MultiHop-RAG null) question uses
  runs/answer_verdicts/no_answer_gold.
- gold facts found >=50% / >=75% / 100%: a fact is found only when judged stated with a verified
  quote (facts[].found).
Always split by question type. No model or API calls.

Usage (repo root): uv run python runs/paper_numbers/build.py -> runs/paper_numbers/numbers.json
"""

from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evals.haiku_fact_judge import JudgeTask, normalize  # noqa: E402
from evals.qa_metrics import normalize_answer  # noqa: E402
from evals.subagent_judge import ABSTENTION, answer_key  # noqa: E402

R = ROOT / "runs"
OUT = R / "paper_numbers/numbers.json"
csv.field_size_limit(sys.maxsize)

GENERAL_STORES = [
    "final500/judge/answers",
    "budget_ladder/judge/answers",
    "nograph/judge/answers",
    "fresh500/judge/answers",
    "judge_paper/answers",
    "answer_verdicts/multihop/answers",
    "answer_verdicts/other/answers",
    "answer_verdicts/paper_backfill/answers",
    "qwen/judge/answers",
    "qwen/judge_fair/answers",
]
NO_ANSWER_STORE = "answer_verdicts/no_answer_gold/answers"
LEVELS = {"gold_facts_ge50": 0.5, "gold_facts_ge75": 0.75, "gold_facts_100": 1.0}
METHODS = {"rag": "Normal RAG", "graphrag": "Agentic Hybrid RAG", "raptor": "RAPTOR", "hipporag": "HippoRAG 2"}
MH_TYPES = ["comparison_query", "temporal_query", "inference_query", "null_query"]

rows_out: list[dict] = []
quality: list[dict] = []


def rel(path) -> str:
    text = str(path)
    return text[text.index("runs/"):] if "runs/" in text else text


def emit(**fields) -> None:
    rows_out.append(fields)


def note(issue: str, **fields) -> None:
    quality.append({"issue": issue, **fields})


# ---------------------------------------------------------------- answer verdicts

def load_store(folder: str) -> dict[str, bool]:
    found: dict[str, bool] = {}
    for path in sorted((R / folder).glob("verdicts-answers-*.json")):
        for row in json.loads(path.read_text()):
            if type(row.get("correct")) is bool:
                found.setdefault(row["id"], row["correct"])
    return found


GENERAL: dict[str, bool] = {}
_conflicts = 0
for _store in GENERAL_STORES:
    for _key, _value in load_store(_store).items():
        if _key in GENERAL and GENERAL[_key] != _value:
            _conflicts += 1
        GENERAL.setdefault(_key, _value)
NO_ANSWER = load_store(NO_ANSWER_STORE)
note("answer verdict ids with different verdicts in two general stores (first store in "
     "runs/final500/scripts/report.py order wins, as report.py does)", count=_conflicts)


def is_no_answer_gold(gold: list[str]) -> bool:
    return [g.strip() for g in gold] in (["No answer"], ["Insufficient information."])


def judge(row: dict) -> tuple[bool | None, str]:
    answer = row["answer"] or ""
    if not answer.strip():
        return False, "no_output"
    key = answer_key(row["question"], answer)
    if is_no_answer_gold(row["gold"]):
        if key in NO_ANSWER:
            return NO_ANSWER[key], "no_answer_gold"
        return None, "no_answer_gold_verdict_missing"
    if key in GENERAL:
        return GENERAL[key], "judged"
    return None, "verdict_missing"


# ---------------------------------------------------------------- answer rows

def read_cell(cell: Path) -> tuple[dict[str, dict], str]:
    """Rows by record_id. Committed results_compact.csv first, else results.jsonl."""
    compact = cell / "results_compact.csv"
    jsonl = cell / "results.jsonl"
    rows: dict[str, dict] = {}
    dups = 0
    if compact.exists():
        source = compact
        with compact.open(newline="") as handle:
            for r in csv.DictReader(handle):
                gold = [g for g in r["expected_answers"].split("; ")] if r["expected_answers"] else []
                if r["record_id"] in rows:
                    dups += 1
                rows[r["record_id"]] = {"id": r["record_id"], "type": r["question_type"] or "all",
                                        "question": r["question"], "gold": gold, "answer": r["answer"],
                                        "compact_right": r["answered_right"]}
    elif jsonl.exists():
        source = jsonl
        with jsonl.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["record_id"] in rows:
                    dups += 1
                rows[r["record_id"]] = {"id": r["record_id"], "type": r.get("question_type") or "all",
                                        "question": r["question"], "gold": r.get("expected_answers") or [],
                                        "answer": r.get("answer") or ""}
    else:
        return {}, "absent"
    if dups:
        note("duplicate record_id rows in a cell (last row kept)", cell=rel(cell), count=dups)
    return rows, rel(source)


def read_cells(cells: list[Path]) -> tuple[dict[str, dict], str]:
    rows: dict[str, dict] = {}
    sources = []
    for cell in cells:
        part, source = read_cell(cell)
        rows.update(part)
        sources.append(source if source != "absent" else f"{rel(cell)} (absent)")
    return rows, " + ".join(sources) if len(sources) <= 3 else f"{len(sources)} run folders: " + ", ".join(sources)


ROWS_JUDGED: dict[str, int] = {}
GOLD: dict[str, list[str]] = {}
STATUS_BY_CELL: dict[str, Counter] = {}
NULL_ABSTAIN_WRONG: dict[str, int] = {}
compact_disagree = Counter()


def judged(rows: dict[str, dict], label: str) -> dict[str, tuple[bool | None, str]]:
    out = {}
    ROWS_JUDGED[label] = len(rows)
    STATUS_BY_CELL[label] = Counter()
    NULL_ABSTAIN_WRONG.pop(label, None)
    disagreements = 0
    for rid, row in rows.items():
        value, status = judge(row)
        out[rid] = (value, status)
        GOLD.setdefault(rid, row["gold"])
        STATUS_BY_CELL[label][status] += 1
        if row["type"] == "null_query" and value is False and normalize_answer(row["answer"]) == ABSTENTION:
            NULL_ABSTAIN_WRONG[label] = NULL_ABSTAIN_WRONG.get(label, 0) + 1
        cr = row.get("compact_right")
        if cr is not None and value is not None and cr != "" and int(cr) != int(value):
            disagreements += 1
    if disagreements:
        compact_disagree[label] = disagreements
    else:
        compact_disagree.pop(label, None)
    return out


def answer_stat(verdicts: dict[str, tuple[bool | None, str]], ids: set[str]):
    """(count right, n, problems) over the expected ids."""
    missing_rows = [i for i in ids if i not in verdicts]
    gaps = [i for i in ids if i in verdicts and verdicts[i][0] is None]
    no_output = sum(1 for i in ids if i in verdicts and verdicts[i][1] == "no_output")
    right = sum(1 for i in ids if i in verdicts and verdicts[i][0])
    return right, len(ids), missing_rows, gaps, no_output


def pct(count: int, n: int) -> float:
    return round(100 * count / n, 1)


def emit_answer(base: dict, verdicts, ids: set[str], source: str, quiet: bool = False) -> float | None:
    right, n, missing_rows, gaps, no_output = answer_stat(verdicts, ids)
    if no_output and not quiet:
        note("rows with no model output (scored wrong)", source=source, type=base.get("type"), count=no_output)
    if missing_rows or gaps:
        reason = []
        if missing_rows:
            reason.append(f"{len(missing_rows)} of {n} questions have no answer row")
        if gaps:
            reason.append(f"{len(gaps)} answers have no Haiku verdict")
        emit(**base, measure="answered_right", value=None, count=None, n=n, status="missing",
             reason="; ".join(reason), source=source)
        return None
    emit(**base, measure="answered_right", value=pct(right, n), count=right, n=n, status="ok", source=source)
    return right / n


# ---------------------------------------------------------------- fact rows

def fact_share(row: dict) -> float | None:
    facts = row.get("facts") or []
    if not facts:
        return None
    return sum(1 for f in facts if f["found"]) / len(facts)


FACT_FILES = {
    "final500": R / "final500/judge/per_question.jsonl",
    "fresh500": R / "fresh500/judge/per_question.jsonl",
    "nograph": R / "nograph/judge/per_question.jsonl",
    "musique": R / "musique990/judge/per_question.jsonl",
}
FACTS = {name: [json.loads(line) for line in path.open() if line.strip()] for name, path in FACT_FILES.items()}
TOTAL_FACT_VERDICTS = {name: sum(len(r.get("facts") or []) for r in rows) for name, rows in FACTS.items()}


def facts_by_run(name: str, runs: set[str], rep: str | None = None, dataset: str | None = None):
    out: dict[str, float] = {}
    dups = 0
    for r in FACTS[name]:
        if rel(r["run"]) not in runs:
            continue
        if rep is not None and r.get("rep") != rep:
            continue
        if dataset is not None and r.get("dataset") != dataset:
            continue
        share = fact_share(r)
        if share is None:
            continue
        if r["record_id"] in out:
            dups += 1
        out[r["record_id"]] = share
    if dups:
        note("duplicate fact rows for one question in one cell", file=rel(FACT_FILES[name]), runs=sorted(runs)[:2], count=dups)
    return out


def emit_facts(base: dict, shares: dict[str, float], ids: set[str], source: str) -> dict[str, float] | None:
    have = ids & set(shares)
    if not shares or len(have) < len(ids):
        for measure in LEVELS:
            emit(**base, measure=measure, value=None, count=None, n=len(ids), status="missing",
                 reason=f"fact verdicts for {len(have)} of {len(ids)} questions" if shares else "no fact verdicts for this cell",
                 source=source)
        return None
    out = {}
    for measure, level in LEVELS.items():
        count = sum(1 for i in ids if shares[i] >= level - 1e-9)
        emit(**base, measure=measure, value=pct(count, len(ids)), count=count, n=len(ids), status="ok", source=source)
        out[measure] = count / len(ids)
    return out


# ---------------------------------------------------------------- bootstrap (as runs/selection/paired/analysis.py)

def paired(a: dict[str, float], b: dict[str, float], ids: list[str]) -> dict:
    d = [a[q] - b[q] for q in ids]
    rng = random.Random(1)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(10000))
    return {"value": round(100 * sum(d) / len(d), 1), "ci95_low": round(100 * boots[250], 1),
            "ci95_high": round(100 * boots[9750], 1), "n": len(d),
            "a_only": sum(1 for q in ids if a[q] > b[q]), "b_only": sum(1 for q in ids if b[q] > a[q])}


def as_float(verdicts) -> dict[str, float]:
    return {i: float(bool(v[0])) for i, v in verdicts.items() if v[0] is not None}


# ================================================================ MultiHop-RAG, gpt-6-luna

def mh_ids(path: Path, key: str) -> set[str]:
    return {f"multihop-rag-{i}" for i in json.loads(path.read_text())["multihop_rag"][key]}


EARLIER = mh_ids(R / "final500/questions.json", "all500")
NEW = mh_ids(R / "fresh500/questions.json", "new500")
REG = json.loads((R / "final500/run_registry.json").read_text())
NOGRAPH_REG = json.loads((R / "nograph/run_registry.json").read_text())
FRESH = R / "fresh500/cells/multihop_rag"
BUDGET = R / "budget_ladder/cells/multihop_rag"

ID_TYPE: dict[str, str] = {}


def mh_cell_rows(method: str, k: int, half: str, rep: str = "1"):
    if half == "earlier" and k == 10:
        return read_cells([Path(d) for d in REG["multihop_rag"][method][rep]])
    if half == "earlier":
        return read_cell(BUDGET / method / f"k{k}")
    return read_cell(FRESH / method / f"k{k}")


def mh_nograph_rows(half: str, rep: str = "1"):
    if half == "new":
        return read_cell(FRESH / "graphrag_nograph/new500")
    ct, s1 = read_cells([Path(d) for d in NOGRAPH_REG[rep]])
    ct = {i: r for i, r in ct.items() if r["type"] in ("comparison_query", "temporal_query")}
    if rep != "1":
        return ct, s1
    inf, s2 = read_cell(FRESH / "graphrag_nograph/earlier250")
    inf = {i: r for i, r in inf.items() if r["type"] in ("inference_query", "null_query")}
    return {**ct, **inf}, f"{s1} + {s2}"


def mh_fact_shares(method: str, k: int, half: str, rep: str = "1"):
    if half == "earlier" and k == 10:
        runs = {rel(d) for d in REG["multihop_rag"][method][rep]}
        return facts_by_run("final500", runs, rep=rep, dataset="multihop_rag"), rel(FACT_FILES["final500"]) + f" (method {method}, rep {rep})"
    cell = (BUDGET if half == "earlier" else FRESH) / method / f"k{k}"
    return facts_by_run("fresh500", {rel(cell)}), rel(FACT_FILES["fresh500"]) + f" (run {rel(cell)})"


def mh_nograph_shares(half: str, rep: str = "1"):
    if half == "new":
        cell = rel(FRESH / "graphrag_nograph/new500")
        return facts_by_run("fresh500", {cell}), rel(FACT_FILES["fresh500"]) + f" (run {cell})"
    ct = facts_by_run("nograph", {rel(d) for d in NOGRAPH_REG[rep]})
    src = rel(FACT_FILES["nograph"]) + f" (runs/nograph repeat {rep})"
    if rep == "1":
        cell = rel(FRESH / "graphrag_nograph/earlier250")
        inf = facts_by_run("fresh500", {cell})
        ct = {**ct, **inf}
        src += " + " + rel(FACT_FILES["fresh500"]) + f" (run {cell})"
    return ct, src


SETUPS = [(m, k) for m in METHODS for k in (10, 20, 50, 100)] + [("graphrag_nograph", 10)]
MH_PER_Q: dict[tuple[str, int], dict[str, float]] = {}  # answered right per question, 1,000 set

for method, k in SETUPS:
    halves = {}
    for half in ("earlier", "new"):
        rows, source = mh_nograph_rows(half) if method == "graphrag_nograph" else mh_cell_rows(method, k, half)
        for i, r in rows.items():
            ID_TYPE.setdefault(i, r["type"])
        halves[half] = (judged(rows, source), source, rows)
    label = "Agentic Hybrid RAG, graph off" if method == "graphrag_nograph" else METHODS[method]
    note_text = None
    if method == "graphrag" and k > 10:
        note_text = f"agent's picks filled to {k} with closest chunks (picks + fill)"
    if method == "graphrag_nograph":
        note_text = "agent without graph tools; earlier comparison/temporal from runs/nograph repeat 1"
    per_q = {}
    for t in MH_TYPES:
        ids = {i for i in EARLIER | NEW if ID_TYPE.get(i) == t}
        verdicts = {**halves["earlier"][0], **halves["new"][0]}
        source = f"{halves['earlier'][1]} + {halves['new'][1]}"
        base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t.replace("_query", ""),
                    method=label, passages=k, repeats="1 (earlier half repeat 1 + new half)", note=note_text)
        emit_answer(base, verdicts, ids, source)
        per_q.update({i: v for i, v in as_float(verdicts).items() if i in ids})
        for half, hids in (("earlier", EARLIER), ("new", NEW)):
            sub = {i for i in hids if ID_TYPE.get(i) == t}
            emit_answer(dict(base, question_set=f"1000_{half}_half", repeats="1"), halves[half][0], sub,
                        halves[half][1], quiet=True)
        if t == "null_query":
            continue
        shares, fsrc = {}, []
        for half in ("earlier", "new"):
            s, src = mh_nograph_shares(half) if method == "graphrag_nograph" else mh_fact_shares(method, k, half)
            shares.update({i: v for i, v in s.items() if i in (EARLIER if half == "earlier" else NEW)})
            fsrc.append(src)
        emit_facts(base, shares, ids, " + ".join(fsrc))
    MH_PER_Q[(method, k)] = per_q

for i in EARLIER | NEW:
    if i not in ID_TYPE:
        note("MultiHop-RAG question with no type (absent from every cell)", record_id=i)
type_counts = Counter(ID_TYPE[i] for i in EARLIER | NEW if i in ID_TYPE)
note("MultiHop-RAG 1,000 questions per type", counts={t: type_counts[t] for t in MH_TYPES if type_counts[t]},
     earlier=len(EARLIER), new=len(NEW), overlap=len(EARLIER & NEW))

# ---- earlier half, 10 passages, 3 repeats: mean / min / max (repeat noise)
EARLIER_3REP: dict[str, dict[str, float]] = {}
for method in list(METHODS) + ["graphrag_nograph"]:
    label = "Agentic Hybrid RAG, graph off" if method == "graphrag_nograph" else METHODS[method]
    types = ["comparison_query", "temporal_query"] if method == "graphrag_nograph" else MH_TYPES
    per_rep_verdicts = {}
    per_rep_shares = {}
    sources = {}
    for rep in "123":
        if method == "graphrag_nograph":
            rows, src = mh_nograph_rows("earlier", rep)
            shares, fsrc = mh_nograph_shares("earlier", rep)
        else:
            rows, src = mh_cell_rows(method, 10, "earlier", rep)
            shares, fsrc = mh_fact_shares(method, 10, "earlier", rep)
        per_rep_verdicts[rep] = judged(rows, src)
        per_rep_shares[rep] = shares
        sources[rep] = (src, fsrc)
    qmean = {}
    for t in types:
        ids = {i for i in EARLIER if ID_TYPE.get(i) == t}
        measures = {"answered_right": None, **{m: None for m in LEVELS}} if t != "null_query" else {"answered_right": None}
        for measure in measures:
            vals, counts, ok = [], [], True
            for rep in "123":
                if measure == "answered_right":
                    right, n, mr, gaps, _ = answer_stat(per_rep_verdicts[rep], ids)
                    if mr or gaps:
                        ok = False
                        break
                    counts.append(right)
                else:
                    sh = per_rep_shares[rep]
                    if not ids <= set(sh):
                        ok = False
                        break
                    counts.append(sum(1 for i in ids if sh[i] >= LEVELS[measure] - 1e-9))
                vals.append(pct(counts[-1], len(ids)))
            base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000_earlier_half_3rep",
                        type=t.replace("_query", ""), method=label, passages=10, repeats="3", measure=measure,
                        source=" | ".join(f"rep {r}: {sources[r][0 if measure == 'answered_right' else 1]}" for r in "123"))
            if not ok:
                emit(**base, value=None, n=len(ids), status="missing", reason="a repeat is incomplete or unjudged")
                continue
            emit(**base, value=round(mean(vals), 1), min=min(vals), max=max(vals), per_repeat=vals,
                 counts=counts, n=len(ids), status="ok")
        if t in ("comparison_query", "temporal_query"):
            for i in ids:
                vs = [per_rep_verdicts[r].get(i, (None, ""))[0] for r in "123"]
                if all(v is not None for v in vs):
                    qmean[i] = sum(map(bool, vs)) / 3
    EARLIER_3REP[method] = qmean

# ---- paired differences, answered right
PAIRS_1000 = [
    ("agent_10_vs_normal_rag_10", ("graphrag", 10), ("rag", 10)),
    ("normal_rag_100_vs_agent_10", ("rag", 100), ("graphrag", 10)),
    ("graph_off_10_vs_agent_10", ("graphrag_nograph", 10), ("graphrag", 10)),
    ("picks_fill_100_vs_normal_rag_100", ("graphrag", 100), ("rag", 100)),
]
for name, a, b in PAIRS_1000:
    for t in ("comparison_query", "temporal_query"):
        ids = sorted(i for i in EARLIER | NEW if ID_TYPE.get(i) == t)
        qa, qb = MH_PER_Q[a], MH_PER_Q[b]
        if not all(i in qa and i in qb for i in ids):
            emit(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t.replace("_query", ""),
                 measure="paired_diff_answered_right", comparison=name, value=None, status="missing",
                 reason="a question lacks a judged answer in one setup")
            continue
        res = paired(qa, qb, ids)
        emit(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t.replace("_query", ""),
             measure="paired_diff_answered_right", comparison=name, a=f"{a[0]} k{a[1]}", b=f"{b[0]} k{b[1]}",
             repeats="1", status="ok", method_note="per question, a minus b, points; bootstrap 10,000, seed 1",
             **res)
for name, a, b in [("agent_10_vs_normal_rag_10", "graphrag", "rag"), ("agent_10_vs_graph_off_10", "graphrag", "graphrag_nograph"),
                   ("graph_off_10_vs_agent_10", "graphrag_nograph", "graphrag")]:
    for t in ("comparison_query", "temporal_query"):
        ids = sorted(i for i in EARLIER if ID_TYPE.get(i) == t)
        qa, qb = EARLIER_3REP[a], EARLIER_3REP[b]
        if not all(i in qa and i in qb for i in ids):
            continue
        emit(dataset="multihop_rag", model="gpt-6-luna", question_set="1000_earlier_half_3rep", type=t.replace("_query", ""),
             measure="paired_diff_answered_right", comparison=name, a=a, b=b, repeats="3 (per-question mean)",
             status="ok", method_note="paper method: per-question mean over 3 repeats, a minus b; bootstrap 10,000, seed 1",
             **paired(qa, qb, ids))

# ================================================================ Qwen 3.8 27B, MultiHop-RAG
QWEN = R / "qwen/cells/multihop_rag"
qwen_setups = sorted({p.name.split("_", 1)[1] for p in QWEN.glob("earlier_*")})
for setup in qwen_setups:
    method, kk = setup.rsplit("_k", 1)
    k = int(kk)
    halves = {}
    for half, prefix in (("earlier", "earlier"), ("new", "fresh")):
        rows, source = read_cell(QWEN / f"{prefix}_{setup}")
        halves[half] = (judged(rows, source), source, rows)
    present_types = sorted({r["type"] for h in halves.values() for r in h[2].values()})
    for t in MH_TYPES:
        if t not in present_types:
            continue
        ids = {i for i in EARLIER | NEW if ID_TYPE.get(i) == t}
        base = dict(dataset="multihop_rag", model="qwen3.8-27b", question_set="1000", type=t.replace("_query", ""),
                    method=METHODS[method], passages=k, repeats="1",
                    note="picks + fill to 100" if method == "graphrag" and k == 100 else None)
        emit_answer(base, {**halves["earlier"][0], **halves["new"][0]}, ids, f"{halves['earlier'][1]} + {halves['new'][1]}")
        for half, hids in (("earlier", EARLIER), ("new", NEW)):
            emit_answer(dict(base, question_set=f"1000_{half}_half"), halves[half][0],
                        {i for i in hids if ID_TYPE.get(i) == t}, halves[half][1], quiet=True)
        if t != "null_query":
            emit(**base, measure="gold_facts", value=None, status="missing",
                 reason="no fact verdicts for Qwen cells (RESULTS.md: same passages as gpt-6-luna; no cell inherits another's numbers)",
                 source=None)
extra = sorted(p.name for p in QWEN.iterdir() if p.is_dir() and not p.name.startswith(("earlier_", "fresh_")))
note("Qwen cells outside the two halves, not used", cells=extra)

# ================================================================ HotpotQA and Natural Questions
OTHER_EXPECTED: dict[str, dict[str, set[str]]] = {}
for ds in ("hotpotqa", "natural_questions"):
    ref, _ = read_cells([Path(d) for d in REG[ds]["rag"]["1"]])
    OTHER_EXPECTED[ds] = defaultdict(set)
    for i, r in ref.items():
        OTHER_EXPECTED[ds][r["type"]].add(i)
    for method in METHODS:
        per_rep = {}
        for rep in "123":
            rows, src = read_cells([Path(d) for d in REG[ds][method][rep]])
            runs = {rel(d) for d in REG[ds][method][rep]}
            per_rep[rep] = (judged(rows, src), src, facts_by_run("final500", runs, rep=rep, dataset=ds))
        for t, ids in sorted(OTHER_EXPECTED[ds].items()):
            fact_ids = {i for i in ids if i in per_rep["1"][2]}
            for measure in ["answered_right", *LEVELS]:
                vals, counts, ok = [], [], True
                pool = ids if measure == "answered_right" else fact_ids
                for rep in "123":
                    v, src, sh = per_rep[rep]
                    if measure == "answered_right":
                        right, n, mr, gaps, no_out = answer_stat(v, ids)
                        if no_out:
                            note("rows with no model output (scored wrong)", source=src, type=t, count=no_out)
                        if mr or gaps:
                            ok = False
                            break
                        counts.append(right)
                    else:
                        if not pool or not pool <= set(sh):
                            ok = False
                            break
                        counts.append(sum(1 for i in pool if sh[i] >= LEVELS[measure] - 1e-9))
                    vals.append(pct(counts[-1], len(pool)))
                base = dict(dataset=ds, model="gpt-6-luna", question_set="500", type=t, method=METHODS[method],
                            passages=10, repeats="3", measure=measure,
                            source=("final500 run_registry.json " if measure == "answered_right" else
                                    rel(FACT_FILES["final500"]) + " ") + f"{ds}/{method} reps 1-3",
                            note=None if measure == "answered_right" else f"{len(fact_ids)} of {len(ids)} questions have gold facts")
                if not ok:
                    emit(**base, value=None, n=len(pool), status="missing", reason="a repeat is incomplete or unjudged")
                    continue
                emit(**base, value=round(mean(vals), 1), min=min(vals), max=max(vals), per_repeat=vals,
                     counts=counts, n=len(pool), status="ok")
        for k in (20, 50, 100, 200):
            cells = []
            if k == 20 and method != "rag":
                cells.append(R / f"fresh500/cells/{ds}/{method}/k20")
            ladder = R / f"budget_ladder/cells/{ds}/{method}/k{k}"
            if not cells or (ladder / "results.jsonl").exists() or (ladder / "results_compact.csv").exists():
                cells.append(ladder)
            for cell in cells:
                rows, src = read_cell(cell)
                v = judged(rows, src)
                for t, ids in sorted(OTHER_EXPECTED[ds].items()):
                    base = dict(dataset=ds, model="gpt-6-luna", question_set="500", type=t, method=METHODS[method],
                                passages=k, repeats="1", note=f"cell {rel(cell)}" + (
                                    "; agent picks + fill" if method == "graphrag" and k > 10 else ""))
                    if src == "absent":
                        emit(**base, measure="answered_right", value=None, n=len(ids), status="missing",
                             reason="cell has no answer file", source=rel(cell))
                    else:
                        emit_answer(base, v, ids, src)
                    emit(**base, measure="gold_facts", value=None, status="missing",
                         reason="no fact verdicts for this cell (facts exist only for the 10-passage final500 cells)",
                         source=None)

# ================================================================ MuSiQue
MQ = R / "musique990/cells"
MQ_CELLS = [
    ("Normal RAG", 10, "rag/k10", None),
    ("Normal RAG", 20, "rag/k20", "answered through Relay"),
    ("Normal RAG", 50, "rag/k50", None),
    ("Normal RAG", 100, "rag/k100", None),
    ("Agentic Hybrid RAG", 10, "graphrag/agent", "10 picks"),
    ("Agentic Hybrid RAG, graph off", 10, "graphrag_nograph/agent_flex", "flex pass (reported)"),
    ("Agentic Hybrid RAG, graph off (relay pass)", 10, "graphrag_nograph/agent", "relay pass"),
    ("RAPTOR", 20, "raptor/k20", "20 tree items"),
    ("RAPTOR", 100, "raptor/k100", "100 tree items"),
    ("HippoRAG 2", 20, "hipporag/k20", "20 passages"),
    ("HippoRAG 2", 100, "hipporag/k100", "100 passages"),
    ("Agentic Hybrid RAG, picks + fill", 100, "graphrag/agent_fill100", "agent picks, then Normal RAG fill"),
]


def depth(t: str) -> str:
    return t[0] + "hop"


MQ_PER_Q: dict[str, dict[str, float]] = {}
mq_ref, _ = read_cell(MQ / "rag/k10")
MQ_TYPES = {i: r["type"] for i, r in mq_ref.items()}
groups: dict[str, set[str]] = defaultdict(set)
for i, t in MQ_TYPES.items():
    groups[depth(t)].add(i)
    groups[t].add(i)
    groups["all_depths"].add(i)
for label, k, cell, cell_note in MQ_CELLS:
    rows, src = read_cell(MQ / cell)
    v = judged(rows, src)
    shares = facts_by_run("musique", {rel(MQ / cell)})
    MQ_PER_Q[cell] = as_float(v)
    for g in ["2hop", "3hop", "4hop", "3hop1", "3hop2", "4hop1", "4hop2", "4hop3", "all_depths"]:
        if g not in groups:
            continue
        ids = groups[g]
        base = dict(dataset="musique", model="gpt-6-luna", question_set="990", type=g,
                    type_level="pooled_label_all_depths" if g == "all_depths" else ("depth" if len(g) == 4 else "sub_shape"),
                    method=label, passages=k, repeats="1", note=cell_note)
        emit_answer(base, v, ids, src)
        abst = sum(1 for i in ids if i in rows and (rows[i]["answer"] or "").strip().lower().startswith("insufficient"))
        emit(**base, measure="abstention_rate", value=pct(abst, len(ids)), count=abst, n=len(ids), status="ok",
             source=src, method_note="answer starts with 'Insufficient' (runs/musique990/scripts/analyse.py rule)")
        emit_facts(base, shares, ids, rel(FACT_FILES["musique"]) + f" (run {rel(MQ / cell)})")

MQ_PAIRS = [
    ("agent_vs_normal_rag_10", "graphrag/agent", "rag/k10"),
    ("normal_rag_100_vs_agent", "rag/k100", "graphrag/agent"),
    ("graph_off_flex_vs_agent", "graphrag_nograph/agent_flex", "graphrag/agent"),
    ("graph_off_relay_vs_agent", "graphrag_nograph/agent", "graphrag/agent"),
    ("graph_off_flex_vs_normal_rag_100", "graphrag_nograph/agent_flex", "rag/k100"),
    ("raptor_vs_normal_rag_20", "raptor/k20", "rag/k20"),
    ("hipporag_vs_normal_rag_20", "hipporag/k20", "rag/k20"),
    ("hipporag_vs_raptor_20", "hipporag/k20", "raptor/k20"),
    ("agent_fill100_vs_normal_rag_100", "graphrag/agent_fill100", "rag/k100"),
    ("raptor100_vs_normal_rag_100", "raptor/k100", "rag/k100"),
    ("hipporag100_vs_normal_rag_100", "hipporag/k100", "rag/k100"),
    ("hipporag100_vs_raptor100", "hipporag/k100", "raptor/k100"),
    ("hipporag100_vs_agent_fill100", "hipporag/k100", "graphrag/agent_fill100"),
    ("raptor100_vs_agent_fill100", "raptor/k100", "graphrag/agent_fill100"),
]
for name, a, b in MQ_PAIRS:
    for g in ["2hop", "3hop", "4hop", "all_depths"]:
        ids = sorted(groups[g])
        qa, qb = MQ_PER_Q[a], MQ_PER_Q[b]
        if not all(i in qa and i in qb for i in ids):
            emit(dataset="musique", question_set="990", type=g, measure="paired_diff_answered_right", comparison=name,
                 value=None, status="missing", reason="a question lacks a judged answer in one setup")
            continue
        emit(dataset="musique", model="gpt-6-luna", question_set="990", type=g, measure="paired_diff_answered_right",
             comparison=name, a=a, b=b, repeats="1", status="ok",
             method_note="per question, a minus b, points; bootstrap 10,000, seed 1", **paired(qa, qb, ids))

# ================================================================ runs/selection controls, judge only (earlier 250 / infnull 250)
J = json.loads((R / "judge_paper/runs.json").read_text())
SEL_CT = {f"multihop-rag-{i}" for i in json.loads((R / "nograph/questions.json").read_text())["indices"]}
SEL_IN = {f"multihop-rag-{i}" for i in json.loads((R / "selection/questions_infnull.json").read_text())["indices"]}
PAPER_FACTS = [json.loads(line) for line in (R / "judge_paper/per_question.jsonl").open() if line.strip()]
FILL_FACTS = [json.loads(line) for line in (R / "budget_ladder/judge/gaps-agent-fill100/per_question.jsonl").open() if line.strip()]
FACT_FILES["judge_paper"] = R / "judge_paper/per_question.jsonl"
FACT_FILES["gaps_agent_fill100"] = R / "budget_ladder/judge/gaps-agent-fill100/per_question.jsonl"
TOTAL_FACT_VERDICTS["judge_paper"] = sum(len(r.get("facts") or []) for r in PAPER_FACTS)
TOTAL_FACT_VERDICTS["gaps_agent_fill100"] = sum(len(r.get("facts") or []) for r in FILL_FACTS)
NO_OWN_FACTS = "no fact verdicts of its own"
SEL_CELLS = [  # key, method label, passages, note, fact source
    ("A2_graph_top10", "Agentic Hybrid RAG, hits only", 10, "agent's 10 highest-scoring hits from its own saved searches, no picks (runs/handoff)", "paper"),
    ("A0_vector_top10", "Agentic Hybrid RAG, graph off, hits only", 10, "graph-off agent's 10 highest-scoring hits, no picks (runs/handoff)", "paper"),
    ("B1", "Normal RAG, bge reranker 10 of 50", 10, "bge-reranker-large keeps 10 of the top 50", "paper"),
    ("B4_20", "Normal RAG", 20, "selection top-k ladder", "paper"),
    ("B4_30", "Normal RAG", 30, "selection top-k ladder", "paper"),
    ("B4", "Normal RAG", 50, "selection top-k ladder; top 50 ranked", "paper"),
    ("B4_100", "Normal RAG", 100, "selection top-k ladder", "paper"),
    ("B4_200", "Normal RAG", 200, "selection top-k ladder", NO_OWN_FACTS + " (paper: not scored)"),
    ("B4_rev", "Normal RAG, top 50 reversed", 50, "order control", NO_OWN_FACTS + " (slide_data.py lends B4's; not inherited here)"),
    ("B4_shuf", "Normal RAG, top 50 shuffled", 50, "order control", NO_OWN_FACTS + " (slide_data.py lends B4's; not inherited here)"),
    ("B0_milvus", "Normal RAG, Milvus", 10, "vector store control", "paper"),
    ("agent_milvus", "Agentic Hybrid RAG, graph off, Milvus", 10, "vector store control", "paper"),
    ("CLOSED", "No passages", 0, "closed book", "paper"),
    ("WRONG10", "Another question's passages", 10, "wrong-chunks floor", "paper"),
    ("FORCED_CLOSED", "No passages, forced", 0, "refusal removed from the answer prompt", "none: no passages"),
    ("FORCED_TOP10", "Normal RAG, forced", 10, "refusal removed; reuses Normal RAG's contexts",
     NO_OWN_FACTS + " (reuses Normal RAG 10's contexts; not inherited here)"),
    ("AGENT_FILL100", "Agentic Hybrid RAG, picks + fill", 100, "agent's picks filled to 100 with closest chunks", "fill"),
    ("B0_infnull", "Normal RAG", 10, "inference/null control", NO_OWN_FACTS),
    ("B4_infnull", "Normal RAG", 50, "inference/null control", NO_OWN_FACTS),
    ("B4_20_infnull", "Normal RAG", 20, "inference/null control", NO_OWN_FACTS),
    ("B4_30_infnull", "Normal RAG", 30, "inference/null control", NO_OWN_FACTS),
    ("B4_100_infnull", "Normal RAG", 100, "inference/null control", NO_OWN_FACTS),
    ("B4_200_infnull", "Normal RAG", 200, "inference/null control", NO_OWN_FACTS),
    ("WRONG10_infnull", "Another question's passages", 10, "inference/null control", NO_OWN_FACTS),
]
SEL_Q: dict[str, dict[str, float]] = {}   # per-question mean over repeats, answered right


def emit_mix(base: dict, pairs: list[tuple[bool, str]]) -> None:
    """Three exclusive parts: right; abstained and judged wrong; wrong with a named answer (made up)."""
    n = len(pairs)
    abst = [r is False and normalize_answer(a or "") == ABSTENTION for r, a in pairs]
    right = sum(1 for r, _ in pairs if r)
    ab = sum(abst)
    note_ = "pooled over repeats; abstained = 'Insufficient Information' judged wrong; wrong = judged wrong, not abstained"
    for part, count in (("right", right), ("abstained", ab), ("wrong", n - right - ab)):
        emit(**dict(base, measure=f"answer_mix_{part}", value=pct(count, n), count=count, n=n, status="ok",
                    method_note=note_))
SEL_COVERAGE: list[dict] = []
SEL_MIX: dict[str, dict] = {}


def sel_shares(key: str, source: str, rep: str, dirs: list[str]) -> dict[str, float]:
    if source == "paper":
        rows = [r for r in PAPER_FACTS if r.get("label") == key and r.get("rep") == rep]
    elif source == "fill":
        wanted = {rel(d) for d in dirs}
        rows = [r for r in FILL_FACTS if rel(r["run"]) in wanted]
    else:
        return {}
    return {r["record_id"]: s for r in rows if (s := fact_share(r)) is not None}


for key, label, k, cell_note, fsource in SEL_CELLS:
    qset = SEL_IN if key.endswith("_infnull") else SEL_CT
    reps = J[key]
    per_rep = {}
    for rp, dirs in sorted(reps.items()):
        rows, src = read_cells([Path(d) for d in dirs])
        rows = {i: r for i, r in rows.items() if i in qset}
        v = judged(rows, src)
        per_rep[rp] = (rows, v, sel_shares(key, fsource, rp, dirs), src)
        SEL_COVERAGE.append({"cell": key, "rep": rp, "rows": len(rows), "expected": len(qset),
                             "with_verdict": sum(1 for x in v.values() if x[1] in ("judged", "no_answer_gold")),
                             "no_output_scored_wrong": sum(1 for x in v.values() if x[1] == "no_output"),
                             "without_verdict": sum(1 for x in v.values() if x[0] is None),
                             "source": src})
    types = sorted({ID_TYPE[i] for i in qset})
    for t in types:
        ids = {i for i in qset if ID_TYPE[i] == t}
        base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="earlier250_selection", type=t.replace("_query", ""),
                    method=label, passages=k, repeats=str(len(per_rep)), note=f"{key}: {cell_note}",
                    source=" | ".join(f"rep {rp}: {x[3]}" for rp, x in per_rep.items()))
        gaps = sum(len(ids - set(x[0])) + sum(1 for i in ids if i in x[1] and x[1][i][0] is None) for x in per_rep.values())
        if gaps:
            emit(**base, measure="answered_right", value=None, n=len(ids), status="missing",
                 reason=f"{gaps} answer rows over the repeats lack a Haiku verdict or a row")
        else:
            counts = [sum(1 for i in ids if x[1][i][0]) for x in per_rep.values()]
            vals = [pct(c, len(ids)) for c in counts]
            emit(**base, measure="answered_right", value=round(mean(vals), 1), min=min(vals), max=max(vals),
                 per_repeat=vals, counts=counts, n=len(ids), status="ok")
            SEL_Q[(key, t)] = {i: mean(float(bool(x[1][i][0])) for x in per_rep.values()) for i in ids}
            emit_mix(base, [(bool(x[1][i][0]), x[0][i]["answer"]) for x in per_rep.values() for i in ids])
        if t in ("null_query",):
            continue
        if not fsource in ("paper", "fill"):
            emit(**base, measure="gold_facts", value=None, n=len(ids), status="missing", reason=fsource)
            continue
        okf = all(ids <= set(x[2]) for x in per_rep.values())
        for measure, level in LEVELS.items():
            fb = dict(base, source=("runs/judge_paper/per_question.jsonl label " + key) if fsource == "paper"
                      else "runs/budget_ladder/judge/gaps-agent-fill100/per_question.jsonl")
            if not okf:
                have = min(len(ids & set(x[2])) for x in per_rep.values())
                emit(**fb, measure=measure, value=None, n=len(ids), status="missing",
                     reason=f"fact verdicts for {have} of {len(ids)} questions in the weakest repeat")
                continue
            counts = [sum(1 for i in ids if x[2][i] >= level - 1e-9) for x in per_rep.values()]
            vals = [pct(c, len(ids)) for c in counts]
            emit(**fb, measure=measure, value=round(mean(vals), 1), min=min(vals), max=max(vals), per_repeat=vals,
                 counts=counts, n=len(ids), status="ok")

for t in ("comparison_query", "temporal_query"):
    ids = {i for i in SEL_CT if ID_TYPE[i] == t}
    pairs_ = []
    srcs = []
    for rp in "123":
        rows, src = mh_cell_rows("rag", 10, "earlier", rp)
        srcs.append(src)
        pairs_ += [(bool(judge(rows[i])[0]), rows[i]["answer"]) for i in ids]
    emit_mix(dict(dataset="multihop_rag", model="gpt-6-luna", question_set="earlier250_selection", type=t.replace("_query", ""),
                  method="Normal RAG", passages=10, repeats="3", note="final500 Normal RAG reps 1-3",
                  source=" | ".join(srcs)), pairs_)
    for key in ("graphrag", "rag", "graphrag_nograph"):
        SEL_Q[(key, t)] = EARLIER_3REP[key] if key in EARLIER_3REP else {}
SEL_PAIRS = [
    ("top100_vs_agent", "B4_100", "graphrag"),
    ("picks_fill_100_vs_top100", "AGENT_FILL100", "B4_100"),
    ("picks_fill_100_vs_agent", "AGENT_FILL100", "graphrag"),
    ("agent_vs_hits_only", "graphrag", "A2_graph_top10"),
    ("graph_off_vs_graph_off_hits_only", "graphrag_nograph", "A0_vector_top10"),
    ("agent_vs_reranker", "graphrag", "B1"),
    ("top50_reversed_vs_ranked", "B4_rev", "B4"),
    ("top50_shuffled_vs_ranked", "B4_shuf", "B4"),
    ("forced_top10_vs_normal_rag_10", "FORCED_TOP10", "rag"),
    ("agent_vs_forced_closed", "graphrag", "FORCED_CLOSED"),
    ("top100_vs_forced_closed", "B4_100", "FORCED_CLOSED"),
    ("picks_fill_100_vs_forced_closed", "AGENT_FILL100", "FORCED_CLOSED"),
    ("milvus_graph_off_vs_neo4j_graph_off", "agent_milvus", "graphrag_nograph"),
    ("milvus_rag10_vs_neo4j_rag10", "B0_milvus", "rag"),
]
for name, a, b in SEL_PAIRS:
    for t in ("comparison_query", "temporal_query"):
        qa, qb = SEL_Q.get((a, t)), SEL_Q.get((b, t))
        ids = sorted(i for i in SEL_CT if ID_TYPE[i] == t)
        base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="earlier250_selection", type=t.replace("_query", ""),
                    measure="paired_diff_answered_right", comparison=name, a=a, b=b, repeats="3 (per-question mean)")
        if not qa or not qb or not all(i in qa and i in qb for i in ids):
            emit(**base, value=None, status="missing", reason="one side is missing or incomplete")
            continue
        emit(**base, status="ok", method_note="per-question mean over repeats, a minus b, points; bootstrap 10,000, seed 1",
             **paired(qa, qb, ids))
F500_RAG: dict[str, tuple] = {}
for rp in "123":
    rows_, src_ = mh_cell_rows("rag", 10, "earlier", rp)
    F500_RAG[rp] = (rows_, judged(rows_, src_), src_)
for t in ("inference_query", "null_query"):
    ids = {i for i in SEL_IN if ID_TYPE[i] == t}
    emit_mix(dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000_earlier_half_3rep", type=t.replace("_query", ""),
                  method="Normal RAG", passages=10, repeats="3", source=" | ".join(x[2] for x in F500_RAG.values())),
             [(bool(x[1][i][0]), x[0][i]["answer"]) for x in F500_RAG.values() for i in ids])
    SEL_Q[("rag", t)] = {i: mean(float(bool(x[1][i][0])) for x in F500_RAG.values()) for i in ids}
for name, a, b in [("null_top100_vs_final500_normal_rag_10", "B4_100_infnull", "rag"),
                   ("null_top100_vs_normal_rag_10", "B4_100_infnull", "B0_infnull"),
                   ("null_top200_vs_normal_rag_10", "B4_200_infnull", "B0_infnull")]:
    t = "null_query"
    qa, qb = SEL_Q.get((a, t)), SEL_Q.get((b, t))
    ids = sorted(i for i in SEL_IN if ID_TYPE[i] == t)
    base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="earlier250_selection", type="null",
                measure="paired_diff_answered_right", comparison=name, a=a, b=b,
                repeats="a: 1, b: 3 (per-question mean)")
    if qa and qb and all(i in qa and i in qb for i in ids):
        emit(**base, status="ok", method_note="a minus b, points; bootstrap 10,000, seed 1", **paired(qa, qb, ids))
    else:
        emit(**base, value=None, status="missing", reason="one side is missing or incomplete")
for c in SEL_COVERAGE:
    emit(dataset="multihop_rag", question_set="earlier250_selection", measure="verdict_coverage", cell=c["cell"],
         rep=c["rep"], rows=c["rows"], expected=c["expected"], with_verdict=c["with_verdict"],
         no_output_scored_wrong=c["no_output_scored_wrong"], without_verdict=c["without_verdict"],
         status="ok" if c["without_verdict"] == 0 and c["rows"] == c["expected"] else "missing", source=c["source"])

# ---- 1,000 set, 10 and 100 passages, 3 repeats, with the independent repeats 2 and 3
# (runs/multihop_repeat23_independent; runs/multihop_repeat23 reused repeat 1's retrieval and is not used)
IND = R / "multihop_repeat23_independent"


def ind_repeats(half: str, method: str, k: int, t: str) -> tuple[list[tuple], str]:
    """(answer verdicts, fact shares, answer source, fact source) per repeat, and a provenance note."""
    if half == "new":
        reps = [(FRESH / method / f"k{k}")] + [IND / "new500" / method / f"k{k}" / f"r{r}" for r in (2, 3)]
        note_ = "new half: repeat 1 fresh500, repeats 2-3 independent"
    elif k == 10:
        out = []
        for rep in "123":
            rows, src = mh_cell_rows(method, 10, "earlier", rep)
            shares, fsrc = mh_fact_shares(method, 10, "earlier", rep)
            out.append((judged(rows, src), shares, src, fsrc))
        return out, "earlier half: final500 repeats 1-3"
    elif method in ("rag", "graphrag") and t in ("comparison_query", "temporal_query"):
        key = "B4_100" if method == "rag" else "AGENT_FILL100"
        out = []
        for rep in "123":
            rows, src = read_cells([Path(d) for d in J[key][rep]])
            out.append((judged(rows, src), sel_shares(key, "paper" if key == "B4_100" else "fill", rep, J[key][rep]),
                        src, f"{key} repeat {rep} facts"))
        return out, f"earlier half: runs/selection {key} repeats 1-3 (not repeated by the independent run" + (
            "; every repeat filled from B4_100 repeat 1)" if key == "AGENT_FILL100" else ")")
    else:
        reps = [(BUDGET / method / "k100")] + [IND / "earlier500" / method / "k100" / f"r{r}" for r in (2, 3)]
        note_ = "earlier half: repeat 1 budget_ladder, repeats 2-3 independent"
    out = []
    for path in reps:
        rows, src = read_cell(path)
        out.append((judged(rows, src), facts_by_run("fresh500", {rel(path)}), src,
                    rel(FACT_FILES["fresh500"]) + f" (run {rel(path)})"))
    return out, note_


for k in (10, 100):
    for method, label in METHODS.items():
        for t in MH_TYPES:
            ids = {i for i in EARLIER | NEW if ID_TYPE.get(i) == t}
            parts = [ind_repeats(half, method, k, t) for half in ("earlier", "new")]
            reps = [({**parts[0][0][r][0], **parts[1][0][r][0]}, {**parts[0][0][r][1], **parts[1][0][r][1]}) for r in range(3)]
            notes = [parts[0][1], parts[1][1]]
            if method == "graphrag" and k == 100:
                notes.append("agent picks of that repeat filled to 100 with that repeat's Normal RAG top 100, not a 100-passage agent search")
            for measure in ["answered_right", *LEVELS] if t != "null_query" else ["answered_right"]:
                base = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000_3rep", type=t.replace("_query", ""),
                            method=label, passages=k, repeats="3", measure=measure, note="; ".join(notes),
                            source=" | ".join(f"rep {r + 1}: " + " + ".join(p[0][r][2 if measure == "answered_right" else 3] for p in parts)
                                              for r in range(3)))
                counts = []
                for verdicts, shares in reps:
                    if measure == "answered_right":
                        right, n, mr, gaps, _ = answer_stat(verdicts, ids)
                        if mr or gaps:
                            break
                        counts.append(right)
                    else:
                        if not ids <= set(shares):
                            break
                        counts.append(sum(1 for i in ids if shares[i] >= LEVELS[measure] - 1e-9))
                if len(counts) < 3:
                    emit(**base, value=None, n=len(ids), status="missing", reason="a repeat is incomplete or unjudged")
                    continue
                vals = [pct(c, len(ids)) for c in counts]
                emit(**base, value=round(mean(vals), 1), min=min(vals), max=max(vals), per_repeat=vals,
                     counts=counts, n=len(ids), status="ok")

# ---- floors and answer split on the 1,000 set (and the earlier 250 for comparison with the paper)
YES, NO = normalize_answer("Yes"), normalize_answer("No")
for qname, pool in (("1000", EARLIER | NEW), ("earlier250_selection", SEL_CT)):
    for t in ("comparison_query", "temporal_query", "inference_query", "null_query"):
        ids = [i for i in pool if ID_TYPE.get(i) == t]
        if not ids:
            continue
        golds = [{normalize_answer(g) for g in GOLD[i]} for i in ids]
        yes = sum(1 for g in golds if YES in g)
        yesno = sum(1 for g in golds if g & {YES, NO})
        b = dict(dataset="multihop_rag", question_set=qname, type=t.replace("_query", ""), n=len(ids), status="ok",
                 source="gold answers of the answer rows")
        emit(**b, measure="always_yes_floor", value=pct(yes, len(ids)), count=yes,
             method_note="share of questions whose gold answer is 'Yes' (a property of the gold, not a scored answer)")
        emit(**b, measure="gold_yes_or_no_share", value=pct(yesno, len(ids)), count=yesno)
for k in (10, 100):
    for t in ("comparison_query", "temporal_query", "inference_query", "null_query"):
        ids = {i for i in EARLIER | NEW if ID_TYPE.get(i) == t}
        rows = {}
        for half in ("earlier", "new"):
            rows.update(mh_cell_rows("rag", k, half)[0])
        b = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t.replace("_query", ""),
                 method="Normal RAG", passages=k, repeats="1", n=len(ids), status="ok",
                 method_note="abstained = 'Insufficient Information'; wrong = judged wrong and not abstained")
        emit_mix({k_: v_ for k_, v_ in b.items() if k_ not in ("n", "status", "method_note")},
                 [(bool(judge(rows[i])[0]), rows[i]["answer"]) for i in ids])

# ================================================================ data-quality cross-checks
no_output = {label: c["no_output"] for label, c in STATUS_BY_CELL.items() if c["no_output"]}
note("answer rows with no model output across every scored cell (each scored wrong)",
     count=sum(no_output.values()), cells=no_output)
note("MultiHop-RAG null questions: the model abstained ('Insufficient Information', matching the gold "
     "'Insufficient information.') yet the verdict is wrong (expected 0: these rows use the no_answer_gold verdicts). "
     "Rows per cell (all repeats, both models):",
     total_rows=sum(NULL_ABSTAIN_WRONG.values()), cells=NULL_ABSTAIN_WRONG)
for label, count in sorted(compact_disagree.items()):
    note("answered_right in committed results_compact.csv differs from the verdict recomputed here", source=label, count=count)
for ds, expected in OTHER_EXPECTED.items():
    note(f"{ds} questions per type", counts={t: len(v) for t, v in expected.items()})
note("MuSiQue questions per sub-shape", counts={g: len(v) for g, v in sorted(groups.items())})
HP_RAG20 = read_cell(R / "budget_ladder/cells/hotpotqa/rag/k20")[0]
note("HotpotQA Normal RAG 20-passage cell is a 5-row stub; no full Normal RAG 20 cell exists for HotpotQA or NQ",
     cell="runs/budget_ladder/cells/hotpotqa/rag/k20", rows=len(HP_RAG20))
note("runs/fresh500/cells/multihop_rag_earlier/*/k20 (reasoning high) exist but are not used: RESULTS.md and "
     "summary.py take the earlier 20-passage half from runs/budget_ladder")

# ================================================================ totals
emit(dataset="all", measure="questions", value=len(EARLIER | NEW), type="multihop_rag", status="ok",
     source="runs/final500/questions.json all500 + runs/fresh500/questions.json new500")
emit(dataset="all", measure="questions", value=sum(len(v) for v in OTHER_EXPECTED["hotpotqa"].values()), type="hotpotqa", status="ok",
     source="final500 hotpotqa rag rep 1")
emit(dataset="all", measure="questions", value=sum(len(v) for v in OTHER_EXPECTED["natural_questions"].values()),
     type="natural_questions", status="ok", source="final500 natural_questions rag rep 1")
emit(dataset="all", measure="questions", value=len(groups["all_depths"]), type="musique", status="ok",
     source="runs/musique990/cells/rag/k10")
emit(dataset="all", measure="questions", type="overall", status="ok",
     value=len(EARLIER | NEW) + sum(len(v) for e in OTHER_EXPECTED.values() for v in e.values()) + len(groups["all_depths"]))
emit(dataset="all", measure="answer_rows_scored", value=sum(ROWS_JUDGED.values()), status="ok",
     note="answer rows in every distinct cell or run-folder set this script scored (MultiHop gpt-6-luna and Qwen, "
          "HotpotQA, NQ, MuSiQue); includes HotpotQA/NQ 30/200-passage cells", cells=len(ROWS_JUDGED))
emit(dataset="all", measure="answer_verdicts_distinct", value=len(set(GENERAL) | set(NO_ANSWER)), status="ok",
     source="every verdicts-answers-*.json in " + ", ".join(GENERAL_STORES + [NO_ANSWER_STORE]),
     note="one verdict per distinct (question, normalised answer); many answer rows share one")
emit(dataset="all", measure="answer_verdicts_no_answer_gold", value=len(NO_ANSWER), status="ok", source=NO_ANSWER_STORE)
for name, count in TOTAL_FACT_VERDICTS.items():
    emit(dataset="all", measure="fact_verdicts", type=name, value=count, status="ok", source=rel(FACT_FILES[name]))
emit(dataset="all", measure="fact_verdicts", type="total_all_files", value=sum(TOTAL_FACT_VERDICTS.values()), status="ok",
     note="judge_paper/per_question.jsonl includes cells the paper does not report (A2, A3, B2, B3, B2_milvus)")
frozen: dict[str, int] = {}
for name, rows in FACTS.items():
    for r in rows:
        if r.get("facts"):
            frozen[r["record_id"]] = len(r["facts"])
new_half = {i for i in frozen if i in NEW}
emit(dataset="all", measure="frozen_fact_questions", value=len(frozen), status="ok",
     note=f"distinct questions with frozen gold facts in the four per_question files; {len(new_half)} are MultiHop new half")
emit(dataset="all", measure="frozen_facts", value=sum(frozen.values()), status="ok",
     note=f"facts over those questions; without the MultiHop new half: {len(frozen) - len(new_half)} questions, "
          f"{sum(v for i, v in frozen.items() if i not in NEW)} facts")
emit(dataset="all", measure="fact_question_rows", type="total_four_files",
     value=sum(len(v) for v in FACTS.values()), status="ok")

# ================================================================ judge audits, recomputed from their files
AUDIT = R / "audit/opus_2026-12-04"
picked = json.loads((AUDIT / "sample.json").read_text())
opus = {}
for path in sorted((AUDIT / "verdicts").glob("batch-*.json")):
    for row in json.loads(path.read_text()):
        if type(row.get("correct")) is bool:
            opus[row["id"]] = row["correct"]
haiku_all = dict(GENERAL)
haiku_all.update(NO_ANSWER)
pairs = [(haiku_all[it["key"]], opus[it["key"]], it["dataset"]) for it in picked if it["key"] in haiku_all and it["key"] in opus]


def kappa(pairs_) -> float:
    n = len(pairs_)
    po = sum(1 for h, o, *_ in pairs_ if h == o) / n
    ph = sum(1 for h, *_ in pairs_ if h) / n
    pq = sum(1 for _, o, *_ in pairs_ if o) / n
    pe = ph * pq + (1 - ph) * (1 - pq)
    return (po - pe) / (1 - pe)


emit(dataset="all", measure="audit_answers_opus_vs_haiku", n=len(pairs), sampled=len(picked),
     value=round(100 * sum(1 for h, o, _ in pairs if h == o) / len(pairs), 1), kappa=round(kappa(pairs), 3),
     haiku_right_opus_wrong=sum(1 for h, o, _ in pairs if h and not o),
     haiku_wrong_opus_right=sum(1 for h, o, _ in pairs if o and not h),
     status="ok", source=f"{rel(AUDIT)}/sample.json + verdicts/batch-*.json vs Haiku stores (general first-wins, no_answer_gold override)")
for ds in sorted({p[2] for p in pairs}):
    part = [p for p in pairs if p[2] == ds]
    emit(dataset=ds, measure="audit_answers_opus_vs_haiku", n=len(part),
         value=round(100 * sum(1 for h, o, _ in part if h == o) / len(part), 1),
         haiku_right_pct=round(100 * mean(h for h, *_ in part), 1), opus_right_pct=round(100 * mean(o for _, o, _ in part), 1),
         status="ok", source=f"{rel(AUDIT)}")
f500 = json.loads((R / "final500/judge/audit/report.json").read_text())["overall"]
emit(dataset="multihop_rag+hotpotqa+natural_questions", measure="audit_facts_opus_vs_haiku", n=f500["n"],
     value=round(100 * f500["agreement"], 1), kappa=f500["kappa"], haiku_not_opus_found=f500["haiku_not_opus_found"],
     haiku_found_opus_not=f500["haiku_found_opus_not"], status="ok",
     source="runs/final500/judge/audit/report.json (read, not recomputed from verdict-audit files)")
tasks = {t["id"]: t for t in json.loads((AUDIT / "facts/tasks.json").read_text())}
pending = R / "musique990/judge/judge_pending"
haiku_f = {}
for path in sorted(pending.glob("verdict-*.json")):
    for row in json.loads(path.read_text()):
        task = JudgeTask.model_validate(tasks[row["id"]]) if row["id"] in tasks else None
        for fact in row.get("facts", []):
            verified = bool(task) and any(
                (quote := normalize(str(evidence.get("quote") or "")))
                and any(quote in normalize(item) for item in task.items)
                for evidence in fact.get("evidence", [])
            )
            haiku_f[(row["id"], fact["fact"])] = fact["status"] == "stated" and verified
agree = total = 0
for path in sorted((AUDIT / "facts/verdicts").glob("batch-*.json")):
    for row in json.loads(path.read_text()):
        task = JudgeTask.model_validate(tasks[row["id"]])
        for gold in task.gold:
            for lab in gold["facts"]:
                f = row.get("facts", {}).get(lab)
                if f is None or (row["id"], lab) not in haiku_f:
                    continue
                q = normalize(f.get("quote") or "")
                o = f.get("status") == "stated" and bool(q) and any(q in normalize(it) for it in task.items)
                total += 1
                agree += int(o == haiku_f[(row["id"], lab)])
note("answer audit recomputed here differs slightly from runs/audit/opus_2026-12-04/summary.md (99.3%, kappa 0.984, 13/13): "
     "opus_audit.py reads every runs/**/verdicts-answers-*.json first-wins, this script reads the report.py store list")
emit(dataset="musique", measure="audit_facts_opus_vs_haiku", n=total,
     value=round(100 * agree / total, 1) if total else None, status="ok" if total else "missing",
     reason=None if total else "Haiku verdict files under runs/musique990/judge/judge_pending not found",
     source=f"{rel(AUDIT)}/facts tasks.json + verdicts vs runs/musique990/judge/judge_pending/verdict-*.json")

# ================================================================ paper contradictions
PAPER = "~/Workspace/HPE/work/paper/main.tex"


def find(**want) -> dict | None:
    for r in rows_out:
        if all(r.get(k) == v for k, v in want.items()):
            return r
    return None


def val(**want):
    r = find(**want)
    return None if r is None else r.get("value")


C = []


def check(line: int, what: str, paper: float, ours, source: str, tol: float = 0.05):
    if ours is None:
        C.append({"paper_line": line, "what": what, "paper_value": paper, "our_value": None, "status": "not recomputed / missing", "source": source})
    elif abs(paper - ours) > tol:
        C.append({"paper_line": line, "what": what, "paper_value": paper, "our_value": ours, "status": "differs", "source": source})


E3 = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="1000_earlier_half_3rep", passages=10)
SE = dict(dataset="multihop_rag", model="gpt-6-luna", question_set="earlier250_selection")
ML = list(METHODS.values())
OFF = "Agentic Hybrid RAG, graph off"
METHODS5 = ML + [OFF]


def check_paired(line: int, what: str, dataset: str, question_set: str, comparison: str, type_: str,
                 paper: float, low: float | None = None, high: float | None = None) -> None:
    r = find(dataset=dataset, question_set=question_set, measure="paired_diff_answered_right", comparison=comparison, type=type_)
    for part, paper_value in (("value", paper), ("ci95_low", low), ("ci95_high", high)):
        if paper_value is not None:
            check(line, f"{what} {part}", paper_value, None if r is None else r.get(part), f"{dataset} {question_set} paired")


# generated/tab_multihop.tex: 1,000 questions, one repeat, ten passages; the fifth column is the graph-off ablation.
paper_mh = {
    1: ("comparison", "answered_right", [47.6, 64.8, 45.6, 50.8, 74.8]),
    2: ("comparison", "gold_facts_ge50", [52.8, 72.0, 51.6, 53.2, 76.8]),
    3: ("comparison", "gold_facts_ge75", [26.4, 46.4, 25.2, 28.0, 54.4]),
    4: ("comparison", "gold_facts_100", [19.2, 37.6, 18.4, 20.4, 45.2]),
    6: ("temporal", "answered_right", [46.4, 71.2, 46.8, 55.6, 74.8]),
    7: ("temporal", "gold_facts_ge50", [47.6, 69.2, 47.6, 47.6, 69.6]),
    8: ("temporal", "gold_facts_ge75", [24.0, 40.8, 23.2, 23.2, 44.0]),
    9: ("temporal", "gold_facts_100", [17.2, 30.0, 17.6, 16.8, 32.4]),
    11: ("inference", "answered_right", [96.4, 97.6, 97.2, 95.6, 97.2]),
    12: ("inference", "gold_facts_ge50", [44.4, 57.2, 45.2, 34.8, 67.6]),
    13: ("inference", "gold_facts_ge75", [14.4, 31.2, 13.2, 12.0, 38.4]),
    14: ("inference", "gold_facts_100", [7.6, 17.6, 6.8, 5.6, 19.6]),
    16: ("null", "answered_right", [94.4, 94.4, 94.0, 94.8, 95.2]),
}
for line, (t, m, vals) in paper_mh.items():
    for label, pv in zip(METHODS5, vals):
        check(line, f"generated/tab_multihop.tex {t} {m} {label}", pv,
              val(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t, method=label,
                  passages=10, measure=m), "tab_multihop.tex; question_set=1000, passages 10")

# generated/tab_hotpot_nq.tex: ten passages, means of three repeats.
paper_hotpot_nq = [
    (1, "hotpotqa", "bridge", "answered_right", [82.8, 87.9, 80.1, 84.9]),
    (2, "hotpotqa", "bridge", "gold_facts_ge50", [91.6, 95.7, 90.0, 98.0]),
    (3, "hotpotqa", "bridge", "gold_facts_ge75", [81.2, 88.4, 76.0, 92.0]),
    (4, "hotpotqa", "bridge", "gold_facts_100", [76.8, 84.7, 72.3, 89.2]),
    (6, "hotpotqa", "comparison", "answered_right", [89.3, 89.3, 88.5, 89.7]),
    (7, "hotpotqa", "comparison", "gold_facts_ge50", [98.8, 99.7, 98.8, 99.2]),
    (8, "hotpotqa", "comparison", "gold_facts_ge75", [96.0, 97.3, 95.2, 96.0]),
    (9, "hotpotqa", "comparison", "gold_facts_100", [90.8, 92.4, 90.4, 90.8]),
    (11, "natural_questions", "all", "answered_right", [68.5, 67.3, 66.9, 66.8]),
    (12, "natural_questions", "all", "gold_facts_ge50", [82.6, 83.3, 81.7, 81.2]),
    (13, "natural_questions", "all", "gold_facts_ge75", [72.8, 75.1, 69.4, 71.6]),
    (14, "natural_questions", "all", "gold_facts_100", [63.5, 65.4, 59.1, 61.8]),
]
for line, ds, t, m, vals in paper_hotpot_nq:
    for label, pv in zip(ML, vals):
        check(line, f"generated/tab_hotpot_nq.tex {ds} {t} {m} {label}", pv,
              val(dataset=ds, model="gpt-6-luna", question_set="500", type=t, method=label, passages=10, measure=m),
              "tab_hotpot_nq.tex; passages 10")

# generated/tab_musique.tex: right / abstained / all facts at each depth. Graph-off facts use the relay pass,
# as the table footnote says; its retrieval is shared with the flex pass.
paper_musique = [
    (1, "Normal RAG", 10, [[48.2, 37.9, 44.8], [49.7, 27.9, 14.5], [26.4, 49.7, 0.3]]),
    (2, "Normal RAG", 20, [[52.1, 33.6, 54.2], [56.4, 24.2, 29.1], [30.0, 41.8, 3.6]]),
    (3, "Normal RAG", 50, [[57.3, 28.2, 63.9], [67.0, 17.6, 47.0], [39.4, 34.5, 12.4]]),
    (4, "Normal RAG", 100, [[61.2, 24.8, 73.6], [71.2, 11.5, 59.7], [40.3, 32.7, 20.6]]),
    (5, "Agentic Hybrid RAG", 10, [[60.9, 23.6, 53.0], [60.0, 20.3, 23.3], [37.0, 41.2, 5.5]]),
    (6, OFF, 10, [[67.3, 18.8, 71.5], [67.6, 15.5, 32.1], [39.4, 37.0, 11.5]]),
    (7, "Agentic Hybrid RAG, picks + fill", 100, [[68.5, 18.2, 76.4], [69.1, 12.7, 63.0], [44.8, 31.5, 26.4]]),
    (8, "RAPTOR", 20, [[53.9, 32.7, 53.0], [63.0, 18.5, 28.2], [34.2, 38.2, 1.8]]),
    (9, "RAPTOR", 100, [[61.2, 25.5, 71.2], [68.8, 14.8, 57.0], [45.2, 29.4, 17.6]]),
    (10, "HippoRAG 2", 20, [[66.7, 19.7, 75.5], [63.9, 17.6, 38.5], [36.1, 38.8, 7.9]]),
    (11, "HippoRAG 2", 100, [[69.1, 16.4, 83.0], [70.6, 13.0, 64.2], [41.2, 32.4, 25.2]]),
]
for line, method, k, by_depth in paper_musique:
    for d, vals in zip(("2hop", "3hop", "4hop"), by_depth):
        for m, pv in zip(("answered_right", "abstention_rate", "gold_facts_100"), vals):
            row_method = "Agentic Hybrid RAG, graph off (relay pass)" if method == OFF and m == "gold_facts_100" else method
            check(line, f"generated/tab_musique.tex {method} {k} {d} {m}", pv,
                  val(dataset="musique", model="gpt-6-luna", question_set="990", type=d, method=row_method,
                      passages=k, measure=m), "tab_musique.tex")

# generated/tab_graph.tex: graph on, graph off and the paired difference.
paper_graph = [
    (1, "multihop_rag", "1000", "comparison", 64.8, 74.8, 10.0, 4.4, 16.0, "graph_off_10_vs_agent_10"),
    (2, "multihop_rag", "1000", "temporal", 71.2, 74.8, 3.6, -2.0, 9.2, "graph_off_10_vs_agent_10"),
    (3, "musique", "990", "2hop", 60.9, 67.3, 6.4, 2.1, 10.9, "graph_off_flex_vs_agent"),
    (4, "musique", "990", "3hop", 60.0, 67.6, 7.6, 3.0, 12.1, "graph_off_flex_vs_agent"),
    (5, "musique", "990", "4hop", 37.0, 39.4, 2.4, -1.8, 6.7, "graph_off_flex_vs_agent"),
]
for line, ds, qs, t, agent, off, diff, lo, hi, comparison in paper_graph:
    base = dict(dataset=ds, model="gpt-6-luna", question_set=qs, type=t, passages=10, measure="answered_right")
    check(line, f"generated/tab_graph.tex {ds} {t} agent", agent, val(**base, method="Agentic Hybrid RAG"), "tab_graph.tex")
    check(line, f"generated/tab_graph.tex {ds} {t} graph off", off, val(**base, method=OFF), "tab_graph.tex")
    check_paired(line, f"generated/tab_graph.tex {ds} {t} graph-off minus agent", ds, qs, comparison, t, diff, lo, hi)

# generated/fig_budget.tex: MultiHop-RAG comparison and temporal, one repeat, k in 10/20/50/100.
paper_budget = {
    "comparison": {
        "answered_right": {
            "Normal RAG": [47.6, 62.8, 76.8, 82.4],
            "Agentic Hybrid RAG": [64.8, 75.2, 82.0, 82.8],
            "RAPTOR": [45.6, 63.2, 78.8, 84.0],
            "HippoRAG 2": [50.8, 65.6, 81.2, 82.4],
        },
        "gold_facts_100": {
            "Normal RAG": [19.2, 38.4, 65.2, 78.8],
            "Agentic Hybrid RAG": [37.6, 50.0, 71.6, 80.0],
            "RAPTOR": [18.4, 37.6, 65.2, 80.0],
            "HippoRAG 2": [20.4, 37.6, 66.0, 82.4],
        },
    },
    "temporal": {
        "answered_right": {
            "Normal RAG": [46.4, 56.0, 76.0, 82.8],
            "Agentic Hybrid RAG": [71.2, 69.6, 79.2, 80.0],
            "RAPTOR": [46.8, 57.2, 75.2, 81.6],
            "HippoRAG 2": [55.6, 58.4, 76.8, 80.8],
        },
        "gold_facts_100": {
            "Normal RAG": [17.2, 28.4, 54.4, 78.8],
            "Agentic Hybrid RAG": [30.0, 39.6, 60.8, 80.4],
            "RAPTOR": [17.6, 29.6, 52.8, 74.8],
            "HippoRAG 2": [16.8, 34.8, 54.0, 78.4],
        },
    },
}
for t in ("comparison", "temporal"):
    for measure_index, m in enumerate(("answered_right", "gold_facts_100")):
        for method_index, label in enumerate(ML):
            line = method_index + 1 + 4 * measure_index + (8 if t == "temporal" else 0)
            for k, pv in zip((10, 20, 50, 100), paper_budget[t][m][label]):
                check(line, f"generated/fig_budget.tex {t} {m} {label} k{k}", pv,
                      val(dataset="multihop_rag", model="gpt-6-luna", question_set="1000", type=t, method=label,
                          passages=k, measure=m), "fig_budget.tex; question_set=1000")

# generated/tab_qwen.tex: both answer models on the 1,000-question MultiHop-RAG set.
paper_qwen = [
    (1, "Normal RAG, 10", "Normal RAG", 10, [49.2, 47.2], [47.6, 46.4]),
    (2, "Normal RAG, 20", "Normal RAG", 20, [66.4, 60.4], [62.8, 56.0]),
    (3, "Normal RAG, 50", "Normal RAG", 50, [77.2, 78.0], [76.8, 76.0]),
    (4, "Normal RAG, 100", "Normal RAG", 100, [86.4, 82.0], [82.4, 82.8]),
    (5, "Agentic Hybrid RAG, 10", "Agentic Hybrid RAG", 10, [70.8, 74.8], [64.8, 71.2]),
    (6, "Agent picks + fill, 100", "Agentic Hybrid RAG", 100, [85.2, 83.2], [82.8, 80.0]),
    (7, "RAPTOR, 10", "RAPTOR", 10, [48.8, 48.4], [45.6, 46.8]),
    (8, "RAPTOR, 100", "RAPTOR", 100, [84.4, 82.4], [84.0, 81.6]),
    (9, "HippoRAG 2, 10", "HippoRAG 2", 10, [52.0, 57.2], [50.8, 55.6]),
    (10, "HippoRAG 2, 100", "HippoRAG 2", 100, [85.6, 83.2], [82.4, 80.8]),
]
for line, row_label, method, k, qwen_vals, gpt_vals in paper_qwen:
    for model, model_vals in (("qwen3.8-27b", qwen_vals), ("gpt-6-luna", gpt_vals)):
        for t, pv in zip(("comparison", "temporal"), model_vals):
            check(line, f"generated/tab_qwen.tex {row_label} {model} {t}", pv,
                  val(dataset="multihop_rag", model=model, question_set="1000", type=t, method=method,
                      passages=k, measure="answered_right"), "tab_qwen.tex; question_set=1000")

# generated/tab_controls.tex. Dashes are not checked; they mean no fact measurement in the paper.
for t, pv in zip(("comparison", "temporal"), (62.4, 48.0)):
    check(2, f"generated/tab_controls.tex always-Yes floor {t}", pv,
          val(dataset="multihop_rag", question_set="earlier250_selection", type=t, measure="always_yes_floor"),
          "tab_controls.tex; gold answers")
control_rows = [
    (3, "No passages", "No passages", 0, [0.5, 4.5], [0.0, 0.0]),
    (4, "Another question's passages", "Another question's passages", 10, [0.0, 0.0], [0.0, 0.0]),
    (5, "No passages, forced", "No passages, forced", 0, [76.8, 78.7], None),
    (6, "Normal RAG 10, forced", "Normal RAG, forced", 10, [67.7, 83.5], None),
    (9, "Agent, hits only", "Agentic Hybrid RAG, hits only", 10, [56.3, 66.9], [24.3, 23.5]),
    (10, "Reranker, 10 of 50", "Normal RAG, bge reranker 10 of 50", 10, [59.7, 62.7], [41.6, 24.0]),
    (12, "Normal RAG 100", "Normal RAG", 100, [82.7, 84.8], [78.4, 81.1]),
    (13, "Agent picks + fill", "Agentic Hybrid RAG, picks + fill", 100, [85.6, 85.6], [81.9, 84.5]),
    (15, "Top 50, ranked", "Normal RAG", 50, [76.3, 73.3], [65.1, 53.9]),
    (16, "Top 50, reversed", "Normal RAG, top 50 reversed", 50, [78.1, 75.7], None),
    (17, "Top 50, shuffled", "Normal RAG, top 50 shuffled", 50, [77.3, 76.8], None),
    (18, "Normal RAG 10, Milvus", "Normal RAG, Milvus", 10, [50.9, 50.7], [17.3, 15.2]),
    (19, "Agent, graph off, Milvus", "Agentic Hybrid RAG, graph off, Milvus", 10, [71.7, 76.0], [37.3, 34.4]),
]
for line, row_label, method, k, answer_vals, fact_vals in control_rows:
    for t, pv in zip(("comparison", "temporal"), answer_vals):
        check(line, f"generated/tab_controls.tex {row_label} answered right {t}", pv,
              val(**SE, type=t, method=method, passages=k, measure="answered_right"), "tab_controls.tex")
    if fact_vals is not None:
        for t, pv in zip(("comparison", "temporal"), fact_vals):
            check(line, f"generated/tab_controls.tex {row_label} facts 100 {t}", pv,
                  val(**SE, type=t, method=method, passages=k, measure="gold_facts_100"), "tab_controls.tex")
for t, answer_pv, fact_pv in zip(("comparison", "temporal"), (70.4, 76.5), (36.5, 31.5)):
    check(8, f"generated/tab_controls.tex agent's own picks answered right {t}", answer_pv,
          val(**E3, type=t, method="Agentic Hybrid RAG", measure="answered_right"), "tab_controls.tex; final500 3 repeats")
    check(8, f"generated/tab_controls.tex agent's own picks facts 100 {t}", fact_pv,
          val(**E3, type=t, method="Agentic Hybrid RAG", measure="gold_facts_100"), "tab_controls.tex; final500 3 repeats")

# generated/tab_cost.tex: only the answered-right cells are recomputed here; tokens, calls and dollars come
# from runs/judge_paper/paper_numbers.json, outside this script's rows.
for line, k, vals in [(1, 10, [51.7, 47.7]), (2, 20, [64.8, 55.5]), (3, 30, [70.4, 63.5]),
                      (4, 50, [76.3, 73.3]), (5, 100, [82.7, 84.8]), (6, 200, [85.6, 85.3])]:
    for t, pv in zip(("comparison", "temporal"), vals):
        if k == 10:
            ours = val(**E3, type=t, method="Normal RAG", measure="answered_right")
        else:
            ours = val(**SE, type=t, method="Normal RAG", passages=k, measure="answered_right")
        check(line, f"generated/tab_cost.tex Normal RAG {k} answered right {t}", pv, ours,
              "tab_cost.tex; " + ("final500 3 repeats" if k == 10 else "selection ladder"))
for line, label, vals in [(8, "Agentic Hybrid RAG", [70.4, 76.5]), (9, OFF, [70.1, 74.9])]:
    for t, pv in zip(("comparison", "temporal"), vals):
        check(line, f"generated/tab_cost.tex {label} answered right {t}", pv,
              val(**E3, type=t, method=label, measure="answered_right"), "tab_cost.tex; final500 3 repeats")

# generated/fig_forest.tex, in the order its coordinates appear on line 3.
forest_items = [
    (1, "multihop_rag", "1000", "agent_10_vs_normal_rag_10", "comparison", 17.2, 10.8, 23.6),
    (2, "multihop_rag", "1000", "agent_10_vs_normal_rag_10", "temporal", 24.8, 18.4, 31.6),
    (3, "musique", "990", "agent_vs_normal_rag_10", "2hop", 12.7, 7.9, 17.6),
    (4, "musique", "990", "agent_vs_normal_rag_10", "3hop", 10.3, 5.5, 15.5),
    (5, "musique", "990", "agent_vs_normal_rag_10", "4hop", 10.6, 5.8, 15.5),
    (6, "multihop_rag", "1000", "normal_rag_100_vs_agent_10", "comparison", 17.6, 11.6, 23.6),
    (7, "multihop_rag", "1000", "normal_rag_100_vs_agent_10", "temporal", 11.6, 5.6, 17.2),
    (8, "musique", "990", "normal_rag_100_vs_agent", "2hop", 0.3, -4.8, 5.5),
    (9, "musique", "990", "normal_rag_100_vs_agent", "3hop", 11.2, 6.4, 16.1),
    (10, "musique", "990", "normal_rag_100_vs_agent", "4hop", 3.3, -1.2, 7.9),
    (11, "multihop_rag", "1000", "graph_off_10_vs_agent_10", "comparison", 10.0, 4.4, 16.0),
    (12, "multihop_rag", "1000", "graph_off_10_vs_agent_10", "temporal", 3.6, -2.0, 9.2),
    (13, "musique", "990", "graph_off_flex_vs_agent", "2hop", 6.4, 2.1, 10.9),
    (14, "musique", "990", "graph_off_flex_vs_agent", "3hop", 7.6, 3.0, 12.1),
    (15, "musique", "990", "graph_off_flex_vs_agent", "4hop", 2.4, -1.8, 6.7),
]
for pos, ds, qs, comparison, t, diff, lo, hi in forest_items:
    check_paired(3, f"generated/fig_forest.tex item {pos} {comparison} {t}", ds, qs, comparison, t, diff, lo, hi)

# generated/macros.tex entries used only in prose (the other macro values duplicate the tables or figures above).
check_paired(7, "generated/macros.tex mhFillVsRagHundredComp", "multihop_rag", "1000",
             "picks_fill_100_vs_normal_rag_100", "comparison", 0.4, -3.6, 4.8)
check_paired(27, "generated/macros.tex mhFillVsRagHundredTemp", "multihop_rag", "1000",
             "picks_fill_100_vs_normal_rag_100", "temporal", -2.8, -7.2, 1.6)
for line, t, measure, pv in [(19, "comparison", "always_yes_floor", 61.2),
                             (20, "comparison", "gold_yes_or_no_share", 97.2),
                             (39, "temporal", "always_yes_floor", 47.2),
                             (40, "temporal", "gold_yes_or_no_share", 89.6)]:
    check(line, f"generated/macros.tex {measure} {t} (1,000 set)", pv,
          val(dataset="multihop_rag", question_set="1000", type=t, measure=measure), "macros.tex; gold answers")

# main.tex prose numbers that are hard-coded rather than generated macros, and that these rows recompute.
for d, pv in (("2hop", 12.7), ("3hop", 10.3), ("4hop", 10.6)):
    check_paired(332, f"main.tex MuSiQue agent minus Normal RAG 10 {d}", "musique", "990",
                 "agent_vs_normal_rag_10", d, pv)
for line, method, d, pv in [(333, "Normal RAG", "2hop", 38), (333, "Normal RAG", "3hop", 28), (333, "Normal RAG", "4hop", 50),
                            (334, "Agentic Hybrid RAG", "2hop", 24), (334, "Agentic Hybrid RAG", "3hop", 20),
                            (334, "Agentic Hybrid RAG", "4hop", 41)]:
    check(line, f"main.tex MuSiQue abstention {method} {d} (rounded whole percent)", pv,
          val(dataset="musique", model="gpt-6-luna", question_set="990", type=d, method=method, passages=10,
              measure="abstention_rate"), "main.tex MuSiQue prose", tol=0.5)
check_paired(335, "main.tex MuSiQue Normal RAG 100 minus agent 2hop", "musique", "990",
             "normal_rag_100_vs_agent", "2hop", 0.3, -4.8, 5.5)
check_paired(336, "main.tex MuSiQue Normal RAG 100 minus agent 3hop", "musique", "990",
             "normal_rag_100_vs_agent", "3hop", 11.2, 6.4, 16.1)
for d, pv in (("2hop", 14.5), ("3hop", 7.6), ("4hop", 6.1)):
    check_paired(339, f"main.tex MuSiQue HippoRAG minus Normal RAG 20 {d}", "musique", "990",
                 "hipporag_vs_normal_rag_20", d, pv)
check_paired(340, "main.tex MuSiQue HippoRAG minus RAPTOR all depths", "musique", "990",
             "hipporag_vs_raptor_20", "all_depths", 5.2, 2.6, 7.7)
check_paired(341, "main.tex MuSiQue HippoRAG minus RAPTOR 2hop", "musique", "990",
             "hipporag_vs_raptor_20", "2hop", 12.7, 8.2, 17.3)
check_paired(389, "main.tex MuSiQue graph-off relay minus agent 2hop", "musique", "990",
             "graph_off_relay_vs_agent", "2hop", 3.6, -0.9, 8.2)
check_paired(430, "main.tex MuSiQue graph off minus Normal RAG 100 2hop", "musique", "990",
             "graph_off_flex_vs_normal_rag_100", "2hop", 6.1, 1.8, 10.3)
for line, k, pv in [(426, 10, 82.8), (427, 100, 85.2)]:
    check(line, f"main.tex HotpotQA bridge Normal RAG {k} answered right", pv,
          val(dataset="hotpotqa", model="gpt-6-luna", question_set="500", type="bridge", method="Normal RAG",
              passages=k, measure="answered_right"), "main.tex more-chunks prose")
for t, pv in zip(("comparison", "temporal"), (14.1, 9.6)):
    check_paired(460, f"main.tex agent minus hits-only {t}", "multihop_rag", "earlier250_selection",
                 "agent_vs_hits_only", t, pv)
for t, pv in zip(("comparison", "temporal"), (10.7, 13.9)):
    check_paired(461, f"main.tex agent minus reranker {t}", "multihop_rag", "earlier250_selection",
                 "agent_vs_reranker", t, pv)
for t, pv, lo, hi in (("comparison", 2.9, -0.3, 6.7), ("temporal", 0.8, -2.9, 4.5)):
    check_paired(463, f"main.tex picks+fill 100 minus top 100 {t}", "multihop_rag", "earlier250_selection",
                 "picks_fill_100_vs_top100", t, pv, lo, hi)
for t, pv in zip(("comparison", "temporal"), (-6.4, -2.1)):
    check_paired(493, f"main.tex agent minus forced closed book {t}", "multihop_rag", "earlier250_selection",
                 "agent_vs_forced_closed", t, pv)
for t, pv, lo, hi in (("comparison", 5.9, -2.4, 14.1), ("temporal", 6.1, 0.3, 12.3)):
    check_paired(494, f"main.tex top 100 minus forced closed book {t}", "multihop_rag", "earlier250_selection",
                 "top100_vs_forced_closed", t, pv, lo, hi)
for t, pv in zip(("comparison", "temporal"), (62.4, 48.0)):
    check(490, f"main.tex always-Yes floor {t} (earlier 250)", pv,
          val(dataset="multihop_rag", question_set="earlier250_selection", type=t, measure="always_yes_floor"),
          "main.tex floors prose")
for line, k, t, part, pv in [
    (496, 10, "comparison", "abstained", 31.7), (496, 100, "comparison", "abstained", 0.8),
    (496, 10, "temporal", "abstained", 44.3), (497, 100, "temporal", "abstained", 4.3),
    (497, 10, "comparison", "wrong", 16.5), (497, 100, "comparison", "wrong", 16.5),
    (497, 10, "temporal", "wrong", 8.0), (497, 100, "temporal", "wrong", 10.9),
]:
    check(line, f"main.tex answer mix Normal RAG {k} {t} {part}", pv,
          val(**SE, type=t, method="Normal RAG", passages=k, measure=f"answer_mix_{part}"), "main.tex floors prose")
for k, pv in [(10, 5.6), (100, 10.4)]:
    check(504, f"main.tex null made-up answers Normal RAG {k}", pv,
          val(**SE, type="null", method="Normal RAG", passages=k, measure="answer_mix_wrong"), "main.tex null prose")
check_paired(505, "main.tex null Normal RAG 100 minus Normal RAG 10", "multihop_rag", "earlier250_selection",
             "null_top100_vs_normal_rag_10", "null", -4.8, -8.8, -1.3)

json_out = {
    "generated_by": "runs/paper_numbers/build.py",
    "rules": "answered right = Claude Haiku verdict for every row, no-output rows wrong, gold 'No answer' via "
             "answer_verdicts/no_answer_gold; gold facts found = facts[].found (stated + verified quote); split by type; "
             "MuSiQue all_depths is a pooled label kept for Udit's decision",
    "rows": rows_out,
    "data_quality": quality,
    "paper_contradictions": C,
}
OUT.write_text(json.dumps(json_out, indent=1, ensure_ascii=False, default=str))
missing = [r for r in rows_out if r.get("status") == "missing"]
print(f"{OUT.relative_to(ROOT)}: {len(rows_out)} rows, {len(missing)} missing, {len(quality)} data-quality notes, "
      f"{len(C)} paper contradictions")

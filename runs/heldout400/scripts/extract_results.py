"""Write runs/heldout400/results.json and results.csv: every reported measure,
per type, per method, per repeat and per question.

Answered right is exact match, then the Haiku judge. Facts found are the
Claude Haiku judge's stated facts from runs/final500/judge/claims, counted only
when the quote appears in the retrieved text. Question text and gold answers
come from results.jsonl; prompts and retrieved passages stay out.
"""
import contextlib
import csv
import io
import json
import runpy
from collections import defaultdict
from pathlib import Path

OUT = Path("runs/heldout400")
TYPES = ["comparison_query", "temporal_query", "inference_query", "null_query"]
NAMES = {"rag": "RAG", "raptor": "RAPTOR", "hipporag": "HippoRAG", "graphrag": "Agentic GraphRAG"}

with contextlib.redirect_stdout(io.StringIO()):
    A = runpy.run_path("runs/heldout400/scripts/heldout_analysis.py")
runs, reps, manifest = A["runs"], A["reps"], A["manifest"]

run_tag = {}
for m in manifest:
    if m["run_dir"]:
        run_tag[str(Path(m["run_dir"]).relative_to(Path.cwd()))] = m["tag"]

facts = {}
for line in open(OUT / "haiku_rejudge_agentic" / "per_question.jsonl"):
    r = json.loads(line)
    facts[(run_tag[r["run"]], r["method"], r["record_id"])] = (
        sum(1 for f in r["facts"] if f["found"]), len(r["facts"]))
for line in open("runs/final500/judge/per_question.jsonl"):
    r = json.loads(line)
    if "heldout400" not in r["run"]:
        continue
    facts[(f"r{r['rep']}", r["method"], r["record_id"])] = (
        sum(1 for f in r["facts"] if f["found"]), len(r["facts"]))

meta = {}
for m in manifest:
    if not m["run_dir"] or m["tag"] == "latency":
        continue
    for line in open(m["run_dir"] + "/results.jsonl"):
        r = json.loads(line)
        meta[r["record_id"]] = dict(question=r["question"], type=r["question_type"],
                                    gold=" | ".join(r["expected_answers"]), answer=r["answer"])

per_question = []
for rep in reps:
    for method in NAMES:
        for rec, row in runs[(rep, method)].items():
            found, total = facts.get((rep, method, rec), (0, 0))
            share = found / total if total else None
            per_question.append(dict(
                repeat=rep, method=NAMES[method], method_id=method, record_id=rec,
                question_type=row["type"], question=meta[rec]["question"], gold_answer=meta[rec]["gold"],
                answer=meta[rec]["answer"], exact_match=row["em"], answered_right=row["correct"],
                facts_found=found if total else None, facts_total=total or None, facts_share=share,
                facts_50=None if share is None else int(share >= 0.5),
                facts_75=None if share is None else int(share >= 0.75),
                facts_100=None if share is None else int(share >= 1.0),
                retrieval_recall=row["recall"], abstain=row["abstain"],
                context_tokens=row["ctx"], list_usd=row["usd"], seconds=row["sec"]))

def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None

summary = []
for qt in TYPES:
    for method in NAMES:
        rows = [r for r in per_question if r["question_type"] == qt and r["method_id"] == method]
        if not rows:
            continue
        def block(key):
            repeat_means = [mean([r[key] for r in rows if r["repeat"] == rep]) for rep in reps]
            kept = [x for x in repeat_means if x is not None]
            return dict(mean=mean(repeat_means), repeats=repeat_means,
                        lowest=min(kept) if kept else None, highest=max(kept) if kept else None)
        summary.append(dict(
            question_type=qt, method=NAMES[method], answers=len(rows),
            answered_right=block("answered_right"),
            facts_found_50=block("facts_50"), facts_found_75=block("facts_75"), facts_found_100=block("facts_100"),
            retrieval_recall=block("retrieval_recall"), abstain=block("abstain"),
            context_tokens=mean([r["context_tokens"] for r in rows]),
            list_usd_per_question=mean([r["list_usd"] for r in rows]),
            median_seconds=None))

study = dict(
    dataset="multihop_rag", questions=len({r["record_id"] for r in per_question}),
    questions_per_type=100, repeats=reps, methods=list(NAMES.values()),
    judges="Claude Haiku for answers and facts; facts from runs/final500/judge/claims, "
           "stated with a quote that appears in the retrieved text",
    empty={"answer": "Insufficient Information"})

json.dump(dict(study=study, summary=summary, per_question=per_question),
          open(OUT / "results.json", "w"), indent=1)

cols = ["question_type", "method", "repeat", "record_id", "question", "gold_answer", "answer",
        "exact_match", "answered_right", "facts_found", "facts_total", "facts_share",
        "facts_50", "facts_75", "facts_100", "retrieval_recall", "abstain",
        "context_tokens", "list_usd", "seconds"]
with open(OUT / "results.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(per_question)

print(f"{len(per_question)} question rows, {len(summary)} summary blocks")

# Check the aggregates against the Haiku facts file.
expected = json.load(open(OUT / "gold_facts_by_run_haiku.json"))["per_method"]
bad = 0
for qt in TYPES:
    for method in NAMES:
        for i, rep in enumerate(reps):
            block = expected.get(qt, {}).get(method, {}).get(rep)
            if not block:
                continue
            got = next(s for s in summary if s["question_type"] == qt and s["method"] == NAMES[method])
            pairs = [(got["answered_right"]["repeats"][i], block.get("answered_right")),
                     (got["facts_found_50"]["repeats"][i], block.get("0.5")),
                     (got["facts_found_75"]["repeats"][i], block.get("0.75")),
                     (got["facts_found_100"]["repeats"][i], block.get("1.0"))]
            for ours, theirs in pairs:
                if ours is None or theirs is None:
                    continue
                ours *= 100
                if abs(ours - theirs) > 0.01:
                    bad += 1
                    print(f"  mismatch {qt} {method} {rep}: {ours:.2f} vs {theirs}")
print("aggregate mismatches:", bad)

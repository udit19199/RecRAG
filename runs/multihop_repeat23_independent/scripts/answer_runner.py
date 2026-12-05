from __future__ import annotations

import json, os, re, subprocess, sys, threading, time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runs/multihop_repeat23_independent/scripts"))
sys.path.insert(0, str(ROOT / "runs/budget_ladder/scripts"))

import benchmark
import ladder
from common import RUN, answer_cells

STATUS = RUN / "STATUS.md"


def write(stage: str, progress: str, error: str = "") -> None:
    STATUS.write_text(f"stage: {stage}\nprogress: {progress}\nlast error: {error or 'none'}\nupdated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")


def reset_seconds(text: object) -> int | None:
    text = str(text)
    low = text.lower()
    if "429" not in low and "rate_limit" not in low and "cooldown" not in low and "usage_limit" not in low:
        return None
    match = re.search(r"reset_seconds[^0-9]*(\d+)", text)
    return (int(match.group(1)) + 10) if match else 60


def patch_cooldown() -> None:
    from rag_retrieval import ResponsesLLM
    if getattr(ResponsesLLM.infer, "_repeat23_cooldown", False):
        return
    original = ResponsesLLM.infer

    def infer(self, messages, *, max_output_tokens: int = 4096):
        for attempt in range(30):
            try:
                return original(self, messages, max_output_tokens=max_output_tokens)
            except Exception as exc:
                wait = reset_seconds(exc)
                if wait is None or attempt == 29:
                    raise
                print(f"Relay cooldown: sleeping {wait}s", flush=True)
                time.sleep(wait)
    infer._repeat23_cooldown = True
    ResponsesLLM.infer = infer


def rows(path: Path):
    if not (path / "results.jsonl").exists():
        return []
    return [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines() if line.strip()]


def progress(path: Path) -> tuple[int, int, int]:
    total = sum(1 for line in (path / "retrieval.jsonl").open() if line.strip())
    data = rows(path)
    nonempty = sum(bool(x.get("answer")) for x in data)
    empty = len(data) - nonempty
    return nonempty, total, empty


def reasoning_report(path: Path) -> dict:
    vals = []
    for row in rows(path):
        if not row.get("answer"):
            continue
        calls = [c for c in row.get("question_cost", {}).get("calls", []) if c.get("kind") == "responses" and c.get("model") == "gpt-6-luna"]
        if calls:
            vals.append(calls[-1].get("reasoning_tokens", 0))
    vals.sort()
    return {"answers": len(vals), "zero": sum(v == 0 for v in vals), "median": vals[len(vals) // 2] if vals else 0}


def answer_one(path: Path) -> None:
    from benchmark import answer_saved
    for round_number in range(8):
        answer_saved(path / "retrieval.jsonl")
        nonempty, total, empty = progress(path)
        if nonempty == total:
            report = reasoning_report(path)
            if report["answers"] and report["zero"] / report["answers"] > 0.15:
                raise RuntimeError(f"{path}: reasoning zero share too high: {report}")
            return
        write("running", f"retrying empty/failed answers in {path.relative_to(ROOT)}: {nonempty}/{total}")
    nonempty, total, empty = progress(path)
    raise RuntimeError(f"{path}: still {total - nonempty} empty after retries")


def export_and_judge(k: int) -> None:
    cells = [p for p in answer_cells() if p.parent.parent.name == f"k{k}"]
    for command in ["answers", "facts"]:
        subprocess.run([".venv/bin/python", "runs/fresh500/scripts/judge_export_fresh.py", command, *map(str, cells)], cwd=ROOT, check=True)
    write("running", f"judging k{k} answers")
    subprocess.run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "answers", "--workers", "4"], cwd=ROOT, check=True)
    write("running", f"judging k{k} gold facts")
    subprocess.run([".venv/bin/python", "runs/fresh500/scripts/haiku_claude_runner.py", "judge_pending", "--workers", "4"], cwd=ROOT, check=True)


def main() -> None:
    benchmark.LLMSettings.model_fields["reasoning_effort"].annotation = str
    benchmark.LLMSettings.model_rebuild(force=True)
    benchmark.Settings.model_rebuild(force=True)
    ladder.relay_env()
    os.environ["RECRAG_ANSWER_RESUME"] = "1"
    os.environ["RECRAG_ANSWER_WORKERS"] = "4"
    patch_cooldown()
    cells = answer_cells()
    try:
        for k in [100, 10]:
            for path in [p for p in cells if p.parent.parent.name == f"k{k}"]:
                nonempty, total, _ = progress(path)
                if nonempty == total:
                    continue
                write("running", f"answering {path.relative_to(ROOT)}: {nonempty}/{total}")
                answer_one(path)
            export_and_judge(k)
        done = sum(progress(p)[0] for p in cells)
        total = sum(progress(p)[1] for p in cells)
        write("done" if done == total else "failed", f"answers {done}/{total}; judging complete")
    except Exception as exc:
        write("failed", "corrected repeat run stopped", repr(exc)[:700])
        raise


if __name__ == "__main__":
    main()

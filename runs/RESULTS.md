# Where the results are

This file is the map. It names the cells that count, the answer model, the
repeats, the two measures, where the judge verdicts live, and how far judging
has got. If a number is not reachable from here, it is not a result.

Measures, exact labels only: **Answered right** (Claude Haiku on every answered
question) and **gold facts found** at **≥50%**, **≥75%** and **100%** of a
question's gold facts. Nothing else is a result.

The pipeline is the same for every cell, whichever dataset, method, passage count
or answer model:

1. retrieve the passages for the cell;
2. answer every question in it;
3. Claude Haiku marks every answer;
4. Claude Haiku marks every gold fact against that cell's passages;
5. report both measures per cell, split by question type.

No cell inherits another cell's numbers. Where two cells hold identical passages
the fact verdicts come out identical, and each cell still reports its own row.

Every cell on disk has `results_compact.csv`: question, type, gold answers, the
answer given and `answered_right`. That file is committed for every cell; the raw
`results.jsonl` stays on disk because several cells are over GitHub's per-file
limit. The tables `runs/multihop_results_by_passages.csv`,
`runs/fresh500/results_by_passages.csv`, `runs/musique990/results_by_hop.csv`
and `runs/qwen/results_by_type.csv` are answered right per type.

Split every result by question type. The older-500 and new-500 split is retired
(Udit, 3 Dec 2026): MultiHop-RAG is one set of 1,000 questions.

## MultiHop-RAG — 1,000 questions, 125 of each type

- Questions: `runs/final500/questions.json` (`all500`) and
  `runs/fresh500/questions.json` (`new500`).
- Answer models: gpt-6-luna and Qwen 3.8 27B.
- gpt-6-luna cells, 10 passages, 3 repeats: `runs/final500/run_registry.json`.
- gpt-6-luna cells, 20 / 50 / 100 passages, 1 repeat:
  `runs/budget_ladder/cells/multihop_rag/<method>/k<N>` for the older 500 and
  `runs/fresh500/cells/multihop_rag/<method>/k<N>` for the new 500.
- Agent with the graph off: `runs/nograph` (older 250 comparison and temporal)
  and `runs/fresh500/cells/multihop_rag/graphrag_nograph` (`new500`,
  `earlier250`).
- Agent's picks filled to 100: the agent's k100 cell in the two cell trees above.
- Qwen cells, both halves: `runs/qwen/cells/multihop_rag/earlier_*` and
  `fresh_*`; per-question answers in `*/results_compact.csv`.
- Answer verdicts: `runs/answer_verdicts/multihop/answers` holds a verdict for
  every answer row of both models outside the independent repeats below. The per-run stores it was built from are
  `runs/final500/judge/answers`, `runs/budget_ladder/judge/answers`,
  `runs/nograph/judge/answers` and `runs/fresh500/judge/answers`.
- Gold-fact verdicts: `runs/final500/judge/per_question.jsonl` (older cells,
  partial at 20/50/100 passages) and `runs/fresh500/judge/per_question.jsonl`
  (new cells, the budget_ladder 100-passage cells and the independent repeats).

### Three repeats at 10 and 100 passages: `runs/multihop_repeat23_independent`

- What it adds: repeats 2 and 3, each with its own new retrieval, for the new 500
  (all four methods at 10 and 100), the older 500 at 100 for RAPTOR and HippoRAG 2
  (all types), and the older 500 at 100 for Normal RAG and Agentic Hybrid RAG
  (inference and null only). 24 cells, 9,500 new retrieval rows, 11,000 answers,
  gpt-6-luna at medium reasoning effort (`SPEC.md`).
- Repeat 1: the fresh500 cells (new 500), the budget_ladder cells (older 500 at
  100). The older 500 at 10 already had three repeats in final500. The older 500
  at 100, Normal RAG and Agentic Hybrid RAG on comparison and temporal, were not
  repeated here: their three repeats are `runs/selection` `B4_100` and
  `AGENT_FILL100`, where every repeat is filled from `B4_100` repeat 1.
- Agentic Hybrid RAG at 100 is not a 100-passage agent search: it is that
  repeat's live agent picks at 10 filled to 100 with that repeat's Normal RAG top
  100 (older 500: final500 agent repeat 2 or 3 picks).
- Judged: every answer by Claude Haiku (`runs/fresh500/judge/answers`; null
  questions through `runs/answer_verdicts/no_answer_gold`), every gold fact in
  `runs/fresh500/judge/per_question.jsonl`. Each cell has `results_compact.csv`;
  raw rows stay on disk.
- Checks and results: `validation.json` (`scripts/validate.py`), `analysis.json`
  and `SUMMARY.md` (`scripts/analyse.py`), and the `1000_3rep` rows of
  `runs/paper_numbers/numbers.json`.
- Caveats: RAPTOR at 100 repeats 2-3 were retrieved again after the first pass
  kept only 14-23 items per question (a token cap left on); the capped answers
  are not results. `runs/multihop_repeat23` reused repeat 1's retrieval and is
  not a result. The answer export sent 1,297 already-judged answers to Haiku
  again; 13 verdicts disagree with the older store (12 null-question abstentions,
  scored by no_answer_gold instead; one forced closed-book temporal answer, which
  under first-store-wins moves that cell from 78.7 to 78.9).

## HotpotQA — 500 questions, 20 passages

- Normal RAG, 3 repeats: `runs/final500/hotpotqa/rag`.
- Agent, RAPTOR, HippoRAG, 1 repeat: `runs/fresh500/cells/hotpotqa/*/k20`.
- Answer verdicts: `runs/final500/judge/answers` and
  `runs/answer_verdicts/other/answers`.
- Gold facts: `runs/final500/judge/per_question.jsonl`.

## Natural Questions — 500 questions, 20 passages

- Normal RAG, 3 repeats: `runs/final500/natural_questions/rag`.
- Agent, RAPTOR, HippoRAG, 1 repeat:
  `runs/fresh500/cells/natural_questions/*/k20`.
- Answer verdicts: as HotpotQA. A gold "No answer" question is answered right by
  an abstention, and that is now the judge's call, not a rule.
- Gold facts: `runs/final500/judge/per_question.jsonl`.

## MuSiQue — 990 questions, 330 at each step depth

- Normal RAG at 10 / 20 / 50 / 100 passages: `runs/musique990/cells/rag/k<N>`,
  990 answers each, one repeat.
- Agent: `runs/musique990/cells/graphrag/agent`, 990 answers, one repeat.
- Agent with the graph off: `runs/musique990/cells/graphrag_nograph/agent_flex`
  (reported answers) and `runs/musique990/cells/graphrag_nograph/agent` (relay pass).
- RAPTOR at 20 and 100 tree items: `runs/musique990/cells/raptor/k20` and
  `runs/musique990/cells/raptor/k100`, 990 answers each.
- HippoRAG 2 at 20 and 100 passages: `runs/musique990/cells/hipporag/k20` and
  `runs/musique990/cells/hipporag/k100`, 990 answers each.
- Agent picks filled to 100 with Normal RAG:
  `runs/musique990/cells/graphrag/agent_fill100`, 990 answers. This reuses the
  saved agent picks and is a counterfactual fill cell, not a fresh agent search.
- Answer verdicts: `runs/answer_verdicts/other/answers`.
- Gold-fact verdicts: `runs/musique990/judge/per_question.jsonl`.
- Shareable per-question files: each cell's `results_compact.csv` and
  `runs/musique990/results_by_hop.csv`.

## Judge queues

- Answers: `runs/answer_verdicts/multihop` (done) and `runs/answer_verdicts/other`
  (HotpotQA, Natural Questions, MuSiQue; done).
- Facts: `runs/fresh500/judge`, `runs/final500/judge`,
  `runs/budget_ladder/judge`, `runs/musique990/judge` (done).
- Same runner, prompt, guide and model everywhere:
  `runs/fresh500/scripts/haiku_claude_runner.py`, model `claude-haiku-5-5`.
  Only the folder changes, through `RECRAG_JUDGE_DIR` and
  `RECRAG_JUDGE_STATUS`.

## Reports and the deck

- Older 500 report and tables: `runs/final500/scripts/report.py`.
- The deck (Experiments scene `5KJVp4wI32J`) is the source of truth for what is
  shown; each number on it traces back to a cell above.
- A number from these cells appears nowhere else until it is judged.

## How answered right is scored

Every answer is marked by the Claude Haiku judge; no answer is scored by string
match and no row skips the judge. Two stores hold verdicts: the per-run stores
under `runs/*/judge/answers`, and the backfills in `runs/answer_verdicts/`
(`paper_backfill` for rows the old exact-match shortcut skipped). For questions
whose only gold answer is that there is no answer, the verdicts in
`runs/answer_verdicts/no_answer_gold/` come from the same judge with one added
guide line: saying the question cannot be answered is correct, naming an answer
is wrong. A row with no model output counts as wrong.

## Status, 7 Dec 2026

| Dataset | Answers | Answer judging | Gold facts |
|---|---|---|---|
| MultiHop-RAG, gpt-6-luna | 20,750 | done | done |
| MultiHop-RAG, gpt-6-luna, independent repeats 2-3 at 10 and 100 | 11,000 | done | done |
| MultiHop-RAG, Qwen | 6,500 | done | same passages as gpt-6-luna |
| HotpotQA, all four architectures | done | done | done |
| Natural Questions, all four architectures | done | done | done |
| MuSiQue, Normal RAG 10/20/50/100 | 990 each | done | done |
| MuSiQue, agent | 990 | done | done |
| MuSiQue, agent graph off | 990, two passes (flex and relay) | done | done |
| MuSiQue, RAPTOR k20/k100 | 990 each | done | done |
| MuSiQue, HippoRAG 2 k20/k100 | 990 each | done | done |
| MuSiQue, agent picks + fill 100 | 990 | done | done |

Judge audits (Claude Opus, blind to the Haiku verdict):

| Audit | Items | Agreement | kappa |
|---|---|---|---|
| Answers, every dataset and cell | 3,480 | 99.3% | 0.984 |
| Facts, MultiHop-RAG, HotpotQA, Natural Questions | 200 | 98.0% | 0.96 |
| Facts, MuSiQue | 2,977 | 99.3% | - |


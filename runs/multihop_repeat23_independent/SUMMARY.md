# Independent repeats, MultiHop-RAG 10 and 100 passages

What this is: two more runs (repeats 2 and 3) of every MultiHop-RAG cell at 10 and 100 passages,
each with its own fresh retrieval, answered by gpt-6-luna at medium reasoning effort and marked by
Claude Haiku. With repeat 1 from the earlier runs, every cell below has three repeats.
Validation: `validation.json` (24 cells, 9,500 new retrieval rows, 11,000 answers, none empty).
Repair: RAPTOR at 100 first kept only 14-23 items per question in repeats 2 and 3 (a 3,500-token cap
left on); those four cells were retrieved, answered and judged again with the cap off.

How to read: each cell is the average of 3 repeats, with the lowest and highest repeat in brackets.
Answered right is the Claude Haiku answer verdict; a null question (gold answer "Insufficient
information.") uses the no-answer guide verdicts. Gold facts found counts a question when at
least that share of its gold facts is in the passages. Null questions have no gold facts.
Each type has 250 questions (125 from each half of the 1,000).

Where the three repeats come from:
- New 500, all methods, 10 and 100: repeat 1 is the fresh500 cell; repeats 2 and 3 are this run.
- Earlier 500 at 10: all three repeats are final500 (`runs/final500/run_registry.json`), not this run.
- Earlier 500 at 100, RAPTOR and HippoRAG 2, and Normal RAG / Agentic Hybrid RAG on inference
  and null: repeat 1 is the budget_ladder cell; repeats 2 and 3 are this run.
- Earlier 500 at 100, Normal RAG and Agentic Hybrid RAG on comparison and temporal: this run did
  not repeat them. All three repeats come from `runs/selection` (Normal RAG `B4_100`, agent
  `AGENT_FILL100`). In `AGENT_FILL100` every repeat is filled from `B4_100` repeat 1, so on that
  half only the agent's picks vary between repeats.
- Agentic Hybrid RAG at 100 is not an agent that searched for 100 passages. It is that repeat's
  agent picks (10 passages from a live agent run) filled up to 100 with that repeat's Normal RAG
  top 100.

## Answered right (%)

| Passages | Method | comparison | temporal | inference | null |
|---|---|---|---|---|---|
| 10 | Normal RAG | 48.8 (47.6–50.0) | 45.9 (45.6–46.4) | 95.9 (95.6–96.4) | 94.4 (94.4–94.4) |
| 10 | Agentic Hybrid RAG | 69.7 (64.8–72.8) | 72.5 (71.2–75.2) | 97.6 (97.6–97.6) | 93.7 (92.0–94.8) |
| 10 | RAPTOR | 45.3 (44.8–45.6) | 46.5 (45.6–47.2) | 96.4 (95.6–97.2) | 94.4 (94.0–94.8) |
| 10 | HippoRAG 2 | 50.4 (49.2–51.2) | 54.5 (54.0–55.6) | 95.9 (94.8–97.2) | 94.1 (93.6–94.8) |
| 100 | Normal RAG | 82.7 (82.4–83.2) | 80.1 (77.6–83.6) | 98.9 (98.4–99.6) | 92.7 (91.2–94.0) |
| 100 | Agentic Hybrid RAG | 84.1 (82.8–85.6) | 81.5 (80.0–82.8) | 99.2 (99.2–99.2) | 92.5 (92.0–93.2) |
| 100 | RAPTOR | 80.4 (76.4–84.0) | 77.5 (74.0–81.6) | 98.9 (98.4–99.6) | 91.7 (90.0–93.2) |
| 100 | HippoRAG 2 | 80.8 (79.2–82.4) | 79.3 (77.6–80.8) | 98.1 (97.6–98.8) | 92.7 (92.4–93.2) |

## Gold facts found ≥50% (%)

| Passages | Method | comparison | temporal | inference |
|---|---|---|---|---|
| 10 | Normal RAG | 52.8 (52.8–52.8) | 47.9 (47.6–48.0) | 44.4 (44.4–44.4) |
| 10 | Agentic Hybrid RAG | 74.4 (72.0–77.2) | 69.6 (66.8–72.8) | 60.8 (57.2–64.0) |
| 10 | RAPTOR | 51.6 (51.6–51.6) | 47.6 (47.6–47.6) | 45.2 (45.2–45.2) |
| 10 | HippoRAG 2 | 53.2 (53.2–53.2) | 47.5 (47.2–47.6) | 34.8 (34.8–34.8) |
| 100 | Normal RAG | 97.6 (97.6–97.6) | 97.1 (96.8–97.2) | 98.0 (98.0–98.0) |
| 100 | Agentic Hybrid RAG | 98.0 (98.0–98.0) | 97.5 (97.2–97.6) | 98.5 (98.0–99.2) |
| 100 | RAPTOR | 97.6 (97.6–97.6) | 96.8 (96.8–96.8) | 96.5 (96.4–96.8) |
| 100 | HippoRAG 2 | 97.2 (97.2–97.2) | 97.5 (97.2–97.6) | 98.1 (98.0–98.4) |

## Gold facts found ≥75% (%)

| Passages | Method | comparison | temporal | inference |
|---|---|---|---|---|
| 10 | Normal RAG | 26.4 (26.4–26.4) | 24.0 (24.0–24.0) | 14.4 (14.4–14.4) |
| 10 | Agentic Hybrid RAG | 50.3 (46.4–52.4) | 40.9 (39.6–42.4) | 32.7 (30.8–36.0) |
| 10 | RAPTOR | 25.2 (25.2–25.2) | 23.2 (23.2–23.2) | 13.2 (13.2–13.2) |
| 10 | HippoRAG 2 | 27.9 (27.6–28.0) | 23.1 (22.8–23.2) | 12.0 (12.0–12.0) |
| 100 | Normal RAG | 87.5 (87.2–87.6) | 88.4 (88.4–88.4) | 88.4 (88.4–88.4) |
| 100 | Agentic Hybrid RAG | 89.3 (88.8–89.6) | 90.0 (89.6–90.4) | 90.8 (90.0–91.6) |
| 100 | RAPTOR | 86.0 (85.6–86.4) | 85.7 (85.6–86.0) | 84.7 (84.4–84.8) |
| 100 | HippoRAG 2 | 88.4 (88.0–88.8) | 88.7 (88.0–89.2) | 85.7 (85.2–86.0) |

## Gold facts found 100% (%)

| Passages | Method | comparison | temporal | inference |
|---|---|---|---|---|
| 10 | Normal RAG | 19.5 (19.2–19.6) | 17.2 (17.2–17.2) | 7.6 (7.6–7.6) |
| 10 | Agentic Hybrid RAG | 40.9 (37.6–43.2) | 30.5 (30.0–31.2) | 18.8 (17.6–20.8) |
| 10 | RAPTOR | 18.4 (18.4–18.4) | 17.6 (17.6–17.6) | 6.8 (6.8–6.8) |
| 10 | HippoRAG 2 | 20.4 (20.4–20.4) | 16.7 (16.4–16.8) | 5.6 (5.6–5.6) |
| 100 | Normal RAG | 78.9 (78.0–79.6) | 78.9 (78.4–79.2) | 68.5 (68.0–68.8) |
| 100 | Agentic Hybrid RAG | 81.2 (80.4–82.0) | 80.1 (79.6–80.4) | 71.9 (71.6–72.4) |
| 100 | RAPTOR | 79.9 (79.2–80.4) | 74.5 (74.4–74.8) | 59.7 (58.8–61.2) |
| 100 | HippoRAG 2 | 81.6 (81.2–82.4) | 78.3 (78.0–78.4) | 66.3 (66.0–66.4) |

Missing cells: none.

## Retrieval noise between repeats 2 and 3

Both repeats searched again from scratch. Exact list: same passages in the same order. Exact set:
same passages in any order. Jaccard: shared passages divided by all passages named by either repeat,
averaged over questions. Same rank: share of positions holding the same passage in both repeats.
Questions: 250 per type where both halves were repeated, 125 where only the new half was.

| Passages | Method | Type | Questions | Exact list % | Exact set % | Mean Jaccard | Mean same rank |
|---|---|---|---|---|---|---|---|
| 10 | Normal RAG | comparison | 125 | 97.6 | 99.2 | 0.999 | 0.996 |
| 10 | Normal RAG | temporal | 125 | 99.2 | 100.0 | 1.0 | 0.997 |
| 10 | Normal RAG | inference | 125 | 99.2 | 100.0 | 1.0 | 0.998 |
| 10 | Normal RAG | null | 125 | 97.6 | 99.2 | 0.999 | 0.994 |
| 10 | Agentic Hybrid RAG | comparison | 125 | 0.8 | 12.8 | 0.6 | 0.288 |
| 10 | Agentic Hybrid RAG | temporal | 125 | 1.6 | 11.2 | 0.607 | 0.247 |
| 10 | Agentic Hybrid RAG | inference | 125 | 1.6 | 7.2 | 0.497 | 0.214 |
| 10 | Agentic Hybrid RAG | null | 125 | 2.4 | 5.6 | 0.573 | 0.216 |
| 10 | RAPTOR | comparison | 125 | 99.2 | 100.0 | 1.0 | 0.997 |
| 10 | RAPTOR | temporal | 125 | 100.0 | 100.0 | 1.0 | 1.0 |
| 10 | RAPTOR | inference | 125 | 98.4 | 99.2 | 0.999 | 0.998 |
| 10 | RAPTOR | null | 125 | 96.8 | 100.0 | 1.0 | 0.992 |
| 10 | HippoRAG 2 | comparison | 125 | 97.6 | 98.4 | 0.994 | 0.985 |
| 10 | HippoRAG 2 | temporal | 125 | 96.0 | 99.2 | 0.999 | 0.993 |
| 10 | HippoRAG 2 | inference | 125 | 98.4 | 99.2 | 0.999 | 0.993 |
| 10 | HippoRAG 2 | null | 125 | 95.2 | 98.4 | 0.996 | 0.983 |
| 100 | Normal RAG | comparison | 125 | 76.8 | 97.6 | 1.0 | 0.978 |
| 100 | Normal RAG | temporal | 125 | 78.4 | 97.6 | 1.0 | 0.98 |
| 100 | Normal RAG | inference | 250 | 78.4 | 97.6 | 1.0 | 0.983 |
| 100 | Normal RAG | null | 250 | 71.6 | 97.6 | 1.0 | 0.973 |
| 100 | Agentic Hybrid RAG | comparison | 125 | 0.0 | 60.0 | 0.986 | 0.492 |
| 100 | Agentic Hybrid RAG | temporal | 125 | 1.6 | 72.0 | 0.989 | 0.587 |
| 100 | Agentic Hybrid RAG | inference | 250 | 0.8 | 47.2 | 0.98 | 0.388 |
| 100 | Agentic Hybrid RAG | null | 250 | 1.2 | 74.4 | 0.991 | 0.567 |
| 100 | RAPTOR | comparison | 250 | 75.6 | 99.2 | 1.0 | 0.977 |
| 100 | RAPTOR | temporal | 250 | 76.8 | 98.8 | 1.0 | 0.982 |
| 100 | RAPTOR | inference | 250 | 79.6 | 98.0 | 1.0 | 0.987 |
| 100 | RAPTOR | null | 250 | 69.6 | 96.8 | 0.999 | 0.971 |
| 100 | HippoRAG 2 | comparison | 250 | 82.4 | 98.4 | 1.0 | 0.985 |
| 100 | HippoRAG 2 | temporal | 250 | 87.2 | 99.2 | 1.0 | 0.993 |
| 100 | HippoRAG 2 | inference | 250 | 83.6 | 98.4 | 1.0 | 0.987 |
| 100 | HippoRAG 2 | null | 250 | 78.4 | 97.2 | 0.999 | 0.97 |

Agentic Hybrid RAG at 100 inherits both sources of noise: the agent's picks and the Normal RAG fill.
Repeat 1 against repeats 2 and 3 is in `analysis.json` (`retrieval_noise`, pairs `r1_vs_r2`, `r1_vs_r3`).

Files: `scripts/validate.py` → `validation.json`; `scripts/analyse.py` → `analysis.json` and this file;
`scripts/export_no_answer.py` queued the 19 null-question answers that lacked a no-answer verdict.

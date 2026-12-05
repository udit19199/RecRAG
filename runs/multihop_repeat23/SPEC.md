> Yes, two more runs, but only at 10 and 100 passages: all four methods on the new 500, plus RAPTOR and HippoRAG 2 at 100 on the first 500. That makes every cell at 10 and 100 three runs on all 1,000. Skip 20/50, MuSiQue and Qwen. Judge the 100-passage cells first.

questions_new500: 500, runs/fresh500/questions.json
questions_earlier500: 500, runs/final500/questions.json
new500_cells: rag/graphrag/raptor/hipporag at k10 and k100, repeats r2 and r3
earlier500_cells: raptor/hipporag at k100, repeats r2 and r3
skip: k20, k50, MuSiQue, Qwen
retrieval: reuse the saved retrieval rows, matching the existing repeat design
answer_model: gpt-6-luna
reasoning_effort: medium
route: Relay, http://127.0.0.1:8317/v1
answer_workers: 4
judge_order: k100 first, then k10
judge: Claude Haiku through the existing fresh500 judge pipeline

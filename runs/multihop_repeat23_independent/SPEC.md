> Yes, two more runs, but only at 10 and 100 passages: all four methods on the new 500, plus RAPTOR and HippoRAG 2 at 100 on the first 500. That makes every cell at 10 and 100 three runs on all 1,000. Skip 20/50, MuSiQue and Qwen. Judge the 100-passage cells first.
> We need to fix this, we need to re run them
> The mac is running hot, I told you to use less processes even if it takes time
> Add 1 more worker.
> Can we add another work?

questions_new500: 500
questions_earlier500: 500
new500_cells: rag/graphrag/raptor/hipporag at k10 and k100, repeats r2 and r3
earlier500_cells: raptor/hipporag at k100 all question types, repeats r2 and r3; rag/graphrag at k100 inference and null only, repeats r2 and r3
skip: k20, k50, MuSiQue, Qwen
retrieval: independent retrieval for every repeat
answer_model: gpt-6-luna
reasoning_effort: medium
route: http://127.0.0.1:8317/v1
answer_workers: 4
judge_order: k100 first, then k10
judge: Claude Haiku through the existing fresh500 judge pipeline
retrieval_processes: 3

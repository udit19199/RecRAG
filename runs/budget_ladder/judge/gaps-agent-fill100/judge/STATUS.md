# Gold-fact judging status

stage: scored
updated: 2026-12-01

- Tasks covered by valid verdict files: 744 / 744
- Pending files still needing verdicts: 0
- In flight: none
- Scorer output (uv run python -m evals.haiku_fact_judge score runs/budget_ladder/judge/gaps-agent-fill100):
  - AGENT_FILL100_r1 comparison 125 q: >=50% 122 / >=75% 114 / 100% 103
  - AGENT_FILL100_r1 temporal 125 q: >=50% 124 / >=75% 118 / 100% 107
  - AGENT_FILL100_r2 comparison 125 q: >=50% 122 / >=75% 112 / 100% 101
  - AGENT_FILL100_r2 temporal 125 q: >=50% 124 / >=75% 117 / 100% 105
  - AGENT_FILL100_r3 comparison 125 q: >=50% 122 / >=75% 113 / 100% 103
  - AGENT_FILL100_r3 temporal 125 q: >=50% 123 / >=75% 117 / 100% 105
  - judge statuses: stated 5715, missing 226, contradicted 47; stated-but-unverified 0
  - per-question data: per_question.jsonl in this folder
- Last error: none

# Fresh 500: 500 new MultiHop-RAG questions, so every MultiHop-RAG number covers 1000

Udit, 2 Dec 2026: add 125 new questions per type (comparison, temporal, inference, null) to the
500 already run, giving 250 per type and 1000 in total. Do not rerun the earlier 500. Same prompts,
same models, same judge as before. gpt-6-luna goes through Relay.

questions: runs/fresh500/questions.json `multihop_rag.new500` (seed 20261202, ids absent from every file under runs/)
earlier_500: runs/final500/questions.json `multihop_rag.all500`, results reused as they are
indexes: existing MultiHop-RAG indexes (all 609 corpus articles are in each), no rebuild
methods: Normal RAG, Agentic Hybrid RAG, RAPTOR, HippoRAG
passage_levels: 10, 20, 50, 100 (Agentic Hybrid RAG sends 10; at 20/50/100 its picks come first, then Normal RAG fill, as in runs/budget_ladder)
graph_off: agent with RECRAG_AGENT_NO_GRAPH=1 on the new 500, plus the earlier 500's inference and null questions (their comparison and temporal ones are in runs/nograph)
repeats: 1
answer_model: gpt-6-luna through Relay, http://127.0.0.1:8317/v1
judge: Claude Haiku, the same model id, prompts, scripts and frozen gold facts as final500

# Reasoning level check, 2 Dec 2026

Same 20 prompts from runs/budget_ladder/cells/multihop_rag/rag/k50 (answered at "medium" through
the direct OpenAI API), sent again through Relay. Reasoning tokens per answer:

| Path | Median | Zero-reasoning answers |
|---|---|---|
| Direct API, medium (saved rows) | 47 | 0 of 20 |
| Relay, medium (body) | 0 | 14 of 20 |
| Relay, `gpt-6-luna(medium)` | 0 | 14 of 20 |
| Relay, high | 48.5 | 0 of 20 |
| Relay, xhigh | 74 | 0 of 20 |

Relay "high" reproduces the direct-API "medium" level (17 of 20 answers identical), so every
gpt-6-luna call in this run is sent through Relay with reasoning effort "high", except K=20.
Udit, 2 Dec 2026: the earlier K=20 answers (Relay "medium") are kept, not re-answered ("just because
the model barely thought, doesn't discount them"), so every new K=20 cell is also answered at Relay
"medium" and all K=20 numbers share one setting. K=10, K=50, K=100, the live agent and graph-off use
Relay "high".

retrieval_per_k: Udit, 2 Dec 2026: "Separate searches." Normal RAG, RAPTOR and HippoRAG on the new 500
run one retrieval call per K (10, 20, 50, 100). The agent's K=20/50/100 cells stay picks then Normal
RAG fill, because the agent's hand-off count is written into its prompt.

# Judge setup

Established from runs/final500/judge, runs/final500/judge_prompts.json, evals/haiku_fact_judge.py,
evals/subagent_judge.py and runs/budget_ladder/scripts/reuse_fact_verdicts.py on 2 Dec 2026.

model: Claude Haiku, Claude Code `model: haiku`; canonical model in Claude Code output: `claude-haiku-5-5`
route_final500: Claude Code Agent tool, `subagent_type: general-purpose`, one fresh Haiku subagent per file; batch coordinators only launched files, checked them and relaunched a failed file once; no verdict edited by hand
prompt_version: `2026-11-10.haiku.2`
claims_guide_sha256: `8aeb5cb593d53ee716d7bd6789251a83ad1c26d9a342c8f69b6cbc92b50cc4a1`
fact_judge_guide_sha256: `6029cd3a6883695510e0d248b572e5d0051e126c10c973c1b0481d07d1c914b3`
answer_judge_guide_sha256: `59bda1244425f4293afce69542c3b20b53a0f682e23f73211b8778e32a9110a9`
claims_task_template_sha256: `ce51354ae80916d5d0068ac8a337bb170cffbc82519e7c908ec13e609dd487c4` (N is the three-digit file number)
fact_judge_task_template_sha256: `7cc9fdebd4ff33bf2c6e5223ddb67fdcb822952370cf0c987086244e3374cd7a` (N is the three-digit file number)
answer_judge_task_template_sha256: `4e774cc90e22d522cb232b2b38bdda82cb35e943c270d83b89c3a176f2468854` (N is the three-digit file number)
settings_final500: claims 10 questions per file; fact-judge files about 60,000 characters of retrieved text; answer-judge files 60 answers; items shuffled with seed 20261113; retrieved items de-duplicated and shuffled per question with the fixed seed in `answer_items`; identical question+gold+retrieved-text tasks judged once; exact match before the answer judge; abstentions are not answer-judged
judge_code_sha256: `evals/haiku_fact_judge.py` `6e7110aa10972ae64edc03b12f4dc962aa83f05506ec966dd754117ec65940bb`; `evals/subagent_judge.py` `dd7a5dede92faf11d9ddf0a328c659348f8cec4aa4f1e43dc57d6144bccebf3c`
frozen_gold_facts_final500: `runs/final500/judge/claims/verdict-*.json`, 124 files, 1,233 questions, 22,109 facts; manifest sha256 over sorted file names and file sha256s `4777dec2b31513d96bce3bfb36e5d201968c764365fe096681f1c7cb58bd8ded`; answer verdicts manifest for reuse only `225371ae9a69d4514a0e2a0ea84b01a904022ab14e86bc4e45c0e71804de3ac2` (66 files)
reachability_check_2dec: the original Claude Code OAuth route failed on one tiny `claude -p --model haiku` call with HTTP 403 `oauth_not_allowed_for_organization` ("payment is past due" in the CLI message). A tiny Claude Code CLI call using `--bare --model haiku` with Relay as its Anthropic backend (`ANTHROPIC_BASE_URL=http://127.0.0.1:8317`) succeeded and resolved to canonical `claude-haiku-5-5`; this proves the exact model is reachable through Relay-backed Claude Code, but not through the original OAuth route.
fresh500_route: because the original OAuth route fails, fresh500 judging uses the same Claude Haiku model through `claude --bare -p --model haiku` with Relay as the Anthropic backend; every worker reply is checked for canonical `claude-haiku-5-5`.
fresh500_claims: 375 non-null new questions, 38 files, 2,947 facts in 994 gold sentences, all valid on 2 Dec 2026.
slice5_restart_2dec: after the Mac overload stop, at most 4 parallel Claude workers, under 2 GB RAM total, no extra watcher loops beyond one waitrun; resume from saved verdict files only.

# Slice 1 retrieval decision, 2 Dec 2026
separate_search_per_k: Normal RAG and RAPTOR each make one retrieval call per question per K, asking for exactly K passages; K cells are not cut from the top-100 ranking, and the run records how often each K exactly matches the first K passages of the K=100 search

# Slice 6 graph-off, 2 Dec 2026

slice6_graph_off: RECRAG_AGENT_NO_GRAPH=1; cells runs/fresh500/cells/multihop_rag/graphrag_nograph/new500 (500 questions) and earlier250 (250 inference/null questions); 6 retrieval shards, at most 3 answer workers, retrieval concurrency drops to 3 after repeated Relay 429 cooldowns; reasoning effort high.

# Flex budget, 2 Dec 2026

> use 10 dollars worth of luna from flex pricing. Nothing more.

flex_route: direct OpenAI API (key in .env), no RECRAG_LLM_BASE_URL / RECRAG_RESPONSES_BASE_URL, RECRAG_QUESTION_SERVICE_TIER=flex for question calls and RECRAG_BUILD_SERVICE_TIER=flex for builds (cost.py adds service_tier; a flex 429 never falls back to the default tier for question calls)
flex_reasoning: medium (the direct-API setting every earlier direct run used; Relay high was only the stand-in for it)
flex_cost_meter: the sum of question_cost / build cost `estimated_usd` for calls with service_tier flex (cost.py prices flex at half the list rate)
flex_cells: only cells not yet started; a cell started on Relay finishes on Relay; every K=20 cell stays on Relay medium
flex_caps_usd: slice 1 (RAPTOR k10/k50/k100, Normal RAG k10) 1.20; slice 2 (HippoRAG k10/k50 retrieval and answers) 0.80; slice 3 (agent fill cells k50/k100 answers) 1.00; MuSiQue graph and index build 4.50; MuSiQue Normal RAG k10/k50/k100 answers and live agent 2.50; total 10.00
flex_stop_rule: each job checks its own flex total at least every 25 answers or 100 build chunks and stops before passing its cap; caps are not moved between jobs without the lead
slice6_restart_2dec: after the Mac overload stop, resume from saved rows only; start after slice3 is done; 3 retrieval shards and 3 answer workers; never above 3; processes stay under 2 GB RAM total; Relay cooldown is respected through reset_seconds.
flex_overflow: Udit, 2 Dec 2026: "If they do take more, we can use relay." A cell that would not fit in its job's remaining cap runs whole on Relay after the cooldown (reasoning high; K=20 medium); a flex cell already started finishes on flex.
reasoning_all_medium: Udit, 2 Dec 2026: "use medium everywhere man". Overrides the Relay-high rule above: every call, on Relay and on flex, uses reasoning effort medium. Rows already answered at Relay high are kept; each status file records how many rows per cell are high and medium.
slice6_reasoning_medium_2dec: Udit's later decision overrides the earlier Relay-high rule for this slice: every new gpt-6-luna call is reasoning effort medium on Relay or flex; existing Relay-high rows are kept; slice6 records high and medium row counts in status and verification.

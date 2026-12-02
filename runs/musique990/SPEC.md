# MuSiQue 990: 330 questions per step depth

> Add a harder multi-hop set such as MuSiQue or 2WikiMultiHopQA and run the key setups: Normal RAG at 10, 50 and 100, the agent, and the agent with the graph off.

> use 10 dollars worth of luna from flex pricing. Nothing more.

> Yeah fine, If they do take more, we can use relay, in 2 hours relay will be back.

> use medium everywhere man

> in the final results ... as soon as the 1000 questions across 4 datasets are done at k = 10, 20, 50 and 100

Lead expansion: MuSiQue has 990 questions, 330 each of 2, 3 and 4 steps; Normal RAG adds K=20; the build cap is $4.50 on flex; MuSiQue answers at K=10/50/100 plus the live-agent share have a $2.50 flex cap; K=20, the live agent and graph-off stay on Relay.

source: `musique-upstream/musique_ans_v1.0_dev.jsonl`, read in place, never committed or deleted
source_commit: `22873a405dd809893b22ada0b499299fb612d2df`
source_sha256: `15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`
sample: one `random.Random(42)`; sample 330 source indices per step group in 2hop, 3hop, 4hop order; all selected indices sorted
questions: 990
step_group_counts: 2hop 330, 3hop 330, 4hop 330
frozen_rows: `runs/musique990/questions_rows.json`
frozen_rows_sha256: `b5f8ae2c2c5bcf85d28c25415c72feaf4941307115272ba9cf927be192487712`
hop_counts: 2hop 330, 3hop1 254, 3hop2 76, 4hop1 200, 4hop2 53, 4hop3 77
pages: 9814
chunks: 10187
unique_chunks: 10182
tokens: 1132389
unique_tokens: 1131634
embedding_cost_usd: 0.02264778
corpus_sha256: `60cb0776d0bfafe22f0a66dda3d76fdcda310adf918e88ff10c146420488d918`

build_methods: Normal RAG index and Agentic Hybrid RAG Neo4j graph only; no RAPTOR or HippoRAG
embedding_model: text-embedding-3-small
embedding_dimensions: 1536
llm_model: gpt-6-luna
reasoning_effort: medium
build_route: direct OpenAI flex (`RECRAG_BUILD_SERVICE_TIER=flex`), never default-tier fallback
build_cap_usd: 4.50 hard cap; the script stops at 4.40 to leave a margin
extraction_concurrency: 3
extraction_batch_size: 330
mac_memory_limit: this slice under 2 GB RAM total
neo4j: local Neo4j Desktop at the URI in `.env`
config: `runs/fresh500/config.relay.toml` for non-secret model, chunk, timeout and pricing settings

cells: `rag/k10`, `rag/k20`, `rag/k50`, `rag/k100`, `graphrag/agent`, `graphrag_nograph/agent`
questions_per_cell: 990
repeats: 1
normal_retrieval: one retrieval call per question per K, asking for exactly K
agent_retrieval: live Agentic Hybrid RAG sends 10 items; graph-off uses `RECRAG_AGENT_NO_GRAPH=1`
answer_workers: 3, never more
smoke_check: before every full answer cell, answer 5 and require non-zero reasoning tokens
answer_route: K=10/50/100 on flex within the shared answer cap; K=20, live agent and graph-off on Relay after its cooldown
judging: later by another agent; do not judge here
resume: saved rows only; never redo finished rows
git: commit logical steps by named paths only; do not push

## Extraction concurrency, 2 Dec 2026

extraction_concurrency_deviation: 8, not 3. At 3 the build averaged 8 chunks a minute
(about 16 hours left); at 8 it averages 35-40 with the process at 116 MB, far under the
2 GB Mac limit. Reason: Udit's standing instruction is maximum parallel work. The memory
budget and every other setting are unchanged.

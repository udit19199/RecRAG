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
gpt-6-luna call in this run is sent through Relay with reasoning effort "high". Relay "medium"
under-reasons; the four MultiHop-RAG K=20 cells in runs/budget_ladder were answered that way and are
re-answered here at Relay "high".

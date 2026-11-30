# Budget ladder: four RAG methods at five passage budgets

Udit's words (30 Nov 2026):
> Focus on what is incomplete first in terms of the 4 architectures. Graph off and all that are deeper things. We need all the numbers and comparisons to be complete across 3 datasets. 3 repeats are not a priority. A lot of graphs and all that are still there in neo4j. Utilise them. We will optimise for costs while we do all this.
> Use openai api for embeddings.
> all of these experiments including openai ones should be run via relay.
> For now running the judge is not possible so skip it. Do the other stuff, we will run the judge later.

datasets: multihop_rag,hotpotqa,natural_questions
questions_per_dataset: 500
repeats: 1
methods: rag,graphrag,raptor,hipporag
passage_levels: 20,30,50,100,200
answer_model: gpt-6-luna
reasoning_effort: medium
answer_api: http://127.0.0.1:8317/v1
embedding_model: text-embedding-3-small
judge: skipped
normal_cells: enabled
reuse_existing_answers: none

# Method note, 30 Nov 2026: the Relay bridge answered the same 250 Normal RAG questions at top 10 and top 100. Exact-match answers differed from the saved direct-API rows by more than ordinary direct-API repeat variation, so no saved direct-API answer rows are reused in this ladder. Normal RAG retrieval rows are reused because retrieval is embedding-only; Agentic Hybrid RAG reuses its saved agent searches and graph as Udit asked, then fills the remaining passage budget from Normal RAG. That last part is a passage-budget counterfactual, not a fresh Relay agent-search rerun.

# HippoRAG response cache: inherited query-time response caches are set aside when the index is cloned, so live retrieval-time reranking calls are made through Relay. Construction graph/index content is reused as Udit asked.

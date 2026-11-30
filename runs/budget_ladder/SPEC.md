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

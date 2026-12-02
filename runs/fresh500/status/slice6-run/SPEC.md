# Slice 6 graph-off run spec

> "the agent with the graph off ... on (a) the 500 new questions and (b) the earlier 500's 250 inference_query + null_query questions"
> "reasoning effort MEDIUM everywhere, on Relay and on flex"
> "start now; do not wait for slice 3 ... Resume your capped 3-shard run (3 answer workers, medium, under 2 GB) from the saved rows."

dataset: multihop_rag
method: graphrag_nograph
new500_questions: 500
earlier250_questions: 250
retrieval_shards: 3
answer_workers: 3
graph_off: 1
memory_limit_gb: 2
model: gpt-6-luna
reasoning_effort: medium
embedding_model: text-embedding-3-small

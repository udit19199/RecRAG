# MuSiQue HippoRAG completion

> Finish it, why do we need a fix? What fix? tldr simple english. is it the architecture inherent fault or what

Finish the missing MuSiQue HippoRAG cell end to end: build the index, retrieve and answer every question, then judge every answer and gold fact.

questions: 990
top_k: 20
llm_model: gpt-6-luna
reasoning_effort: medium
embedding_model: text-embedding-3-small
embedding_dimensions: 1536
build_route: flex
answer_route: flex
openie_workers: 8
answer_workers: 3
parser_deviation: accept `entities` as another name for `named_entities`; treat `{}` as no entities
build_cost_cap_usd: 1.45 for this resumed process
mac_memory_limit: one Python build process, previously about 116 MB, under 2 GB
resume: use the existing response cache and finished rows; never redo finished rows

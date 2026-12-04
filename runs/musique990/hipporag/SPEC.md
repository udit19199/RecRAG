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

## Extraction concurrency, 4 Dec 2026

extraction_concurrency_deviation: 16, not 8. At 8 the resumed build averaged about 37 chunks a minute and the process stayed near 335 MB, far under the 2 GB Mac limit. The work is network-waiting; the model, prompts, cache keys and budget cap are unchanged.

## Output-field variants, 4 Dec 2026

The first completed extraction pass produced two more model-output variants. Besides the 65 NER rows already recorded, 79 triple replies put the list under `triple_list` rather than HippoRAG's expected `triples`. These count as malformed model outputs, not a HippoRAG architecture failure. The runner accepts the alias so the cached replies can be parsed. Three further chunks had transient flex `429 flex_unavailable` errors and are re-asked on retry. No prompt, graph, retrieval, ranking, or scoring rule changes.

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

## Final state, 4 Dec 2026

complete: yes. The index finished, all 990 questions were retrieved and answered, and every answer and gold fact was judged.

index: 73,883 phrase nodes, 10,182 passage nodes, 105,538 extracted triples, 250,907 total triples; final resumed build process 771 seconds.

costs: the metered final resumed build process cost $0.0453767, mostly embeddings, because earlier extraction generations were replayed from cache. Across all HippoRAG extraction attempts the unique extraction generations are 2,662,291 prompt / 1,504,140 completion tokens for NER and 6,207,087 prompt / 4,071,882 completion tokens for triples. Logged extraction spend is about $2.0854 at the mixed standard/flex rates used, but it is not ledger-perfect because the early attempts predate the build-cost ledger and cache metadata does not record service tier or fallback. Retrieval plus answering cost $0.408807235: retrieval $0.2292059875 and answering $0.1796012475. The estimated historical construction plus question-time total is therefore about $2.54; including abandoned duplicate embedding passes, about $2.54-$2.58.

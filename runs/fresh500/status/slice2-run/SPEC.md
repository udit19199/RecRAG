# Slice 2 run spec

> for each K (10, 20, 50, 100) run its own retrieval call asking for exactly K passages, instead of cutting one top-100 search. Same code, same settings, same index; only top_k differs per call.
> Hard limits from now on: never raise worker counts above the number given here; keep your processes under 2 GB RAM total; no extra watcher loops (one waitrun at most). Resume from saved rows; do not redo finished rows.
> Your flex cells (cap $0.80): HippoRAG k10 and k50, retrieval and answers (HippoRAG reranking calls count toward the cap). Start them now; this replaces the earlier wait for slice 1. HippoRAG k100 (105/500 retrieved on Relay) and k20 stay on Relay after the cooldown.
> use medium everywhere man

dataset: multihop_rag
questions: 500 fresh questions from runs/fresh500/questions.json multihop_rag.new500
method: HippoRAG, existing MultiHop-RAG index clone only, no rebuild
retrieval: one separate HippoRAG search per K, top_k exactly 10, 20, 50 and 100
retrieval_order_flex: 50, then 10 (50 first so its cache can serve the overlapping rerank prompts)
retrieval_order_relay: 100, then 20 after the Relay cooldown
variation_report: runs/fresh500/status/slice2_k_variation.json
reasoning_effort: medium for every new call, Relay or flex; existing Relay-high rows are kept
k10_route: direct OpenAI flex, cap shared with k50
k50_route: direct OpenAI flex, cap shared with k10
k20_route: Relay medium after cooldown
k100_route: Relay medium after cooldown; resume the 105 saved Relay rows
flex_cap_usd: 0.80 for k10 and k50 retrieval plus answers, including HippoRAG reranking calls
flex_cost_meter: sum estimated_usd for successful response calls whose service_tier is flex
flex_verification: 5 answers must show service_tier flex before a full cell; record median reasoning tokens but zero reasoning is not a stop condition
answer_workers: 3, never higher
memory_budget: under 2 GB total for slice-2 processes
output: runs/fresh500/cells/multihop_rag/hipporag/k{10,20,50,100}

# Slice 2 run spec

> for each K (10, 20, 50, 100) run its own retrieval call asking for exactly K passages, instead of cutting one top-100 search. Same code, same settings, same index; only top_k differs per call. Drop the prefix-of-top-100 validation check and instead record, per K, how many questions' passages equal the first K of the top-100 search (that is the variation Udit wants measured). K=20 cells stay Relay reasoning medium, K=10/50/100 stay high. 6 answer workers, drop to 3 on repeated 429s.
> Hard limits from now on: never raise worker counts above the number given here
> then resume with --workers 3

dataset: multihop_rag
questions: 500 fresh questions from runs/fresh500/questions.json multihop_rag.new500
method: HippoRAG, existing MultiHop-RAG index clone only, no rebuild
retrieval: one separate HippoRAG search per K, top_k exactly 10, 20, 50 and 100
retrieval_order: 100, 50, 20, 10
variation_report: runs/fresh500/status/slice2_k_variation.json
k10_settings_reasoning: high
k20_settings_reasoning: medium
k50_settings_reasoning: high
k100_settings_reasoning: high
answer_workers: 3, never higher
output: runs/fresh500/cells/multihop_rag/hipporag/k{10,20,50,100}

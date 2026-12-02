# Qwen answer model on saved MultiHop-RAG evidence

> Use modal for the qwen model. qwen 3.8 27B.

Bhanu's item 3: a second, smaller, open answer model. Only the answer model changes.
Prompts, instructions, retrieved passages and scoring stay exactly as they are. Judging is
done later by another agent; this run stops at exact match and answer-file checks.

model: Qwen/Qwen3.8-27B
model_revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
serving: vLLM OpenAI-compatible server on Modal
vllm_image: vllm/vllm-openai:v0.34.0
initial_context_length: 65536
gpu: H100 80GB
fallback_gpu: A100 80GB only if H100 is unavailable
questions: 250 comparison_query + temporal_query questions from runs/nograph/questions.json indices
repeats: 1
answers: 750
cells: rag_k10, rag_k100, graphrag_k10 under runs/qwen/cells/multihop_rag
normal_evidence: runs/budget_ladder/cells/multihop_rag/rag/k100/retrieval.jsonl cut to the first 10 and first 100 passages
agent_evidence: final500 Agentic Hybrid RAG repeat 1 retrieval, the 10 items sent to the answer model
answer_api: OpenAI Responses API at RECRAG_LLM_BASE_URL=<modal url>/v1
answer_request: client.responses.create with reasoning effort medium, max_output_tokens 4096, store false
thinking: Qwen default thinking mode, with reasoning tokens recorded when returned
concurrency: 16 parallel answers
pilot: 5 questions per cell before the full run, with non-empty short-answer format, token and second counts checked
fresh500_later: one command builds and answers the same three setups for fresh500's 250 comparison+temporal questions when its retrieval exists
judge: none in this run

## 1000-question expansion, 2 Dec 2026

> I want all 1000 questions covered.

> Same model, server, prompts and checks as your finished run; do not redo the 750 answers you have.

> comparison_query + temporal_query (500 questions): Normal RAG, RAPTOR, HippoRAG and the agent at K=10 and K=100; Normal RAG also at K=20 and K=50.
> inference_query + null_query (500 questions): Normal RAG at K=10 and K=100, and the agent's 10 picks.

> Goal: finish the whole 1000-question plan you were given (qwen-1000 message) inside $25 of Modal billing. Hard cap $24; stop and stop the app if reached, and report what is left.

questions_total: 1000 (runs/final500/questions.json multihop_rag.all500 plus runs/fresh500/questions.json multihop_rag.new500)
question_types_per_half: 125 comparison_query, 125 temporal_query, 125 inference_query, 125 null_query
planned_answers_total: 6500
already_answered_first_run: 750
new_answers_needed_maximum: 5750
ready_now_before_fresh_slices_2_3: 4500
blocked_until_fresh_slices_2_3: 1250
comparison_temporal_setups_per_half: rag_k10, rag_k20, rag_k50, rag_k100, raptor_k10, raptor_k100, hipporag_k10, hipporag_k100, graphrag_k10, graphrag_k100
inference_null_setups_per_half: rag_k10, rag_k100, graphrag_k10
cell_layout: separate earlier and fresh halves, runs/qwen/cells/multihop_rag/earlier_<setup> and fresh_<setup>
earlier_k10_source: final500 repeat 1 retrieval shards in runs/final500/run_registry.json
earlier_k20_k50_k100_source: runs/budget_ladder/cells/multihop_rag/<method>/k<K>/retrieval.jsonl
fresh_source: runs/fresh500/cells/multihop_rag/<method>/k<K>/retrieval.jsonl
agent_k100: graphrag k100 fill cell, trace agent_r1_then_top100_fill
reuse_rule: copy a first-run answer only when its saved evidence is exactly the evidence of the expanded cell; identical rows are not recomputed, rows with different evidence are new inputs rather than redone rows
context_length: 32768
prefix_caching: enabled
modal_weight_cache: Modal Volume recrag-qwen-hf-cache mounted at /root/.cache/huggingface
modal_vllm_cache: Modal Volume recrag-qwen-vllm-cache mounted at /root/.cache/vllm
container_policy: one H100 container for each continuous busy period; stop it when nothing runnable remains or the money cap is reached
parallelism_policy: read vLLM GPU KV cache size and maximum concurrency at startup; use about 1.5x that concurrency for the real prompt mix, starting no higher than 64 and backing off on preemption, KV pressure or rising errors
modal_hard_cap_usd: 24
modal_target_cap_usd: 25
billing_check: after every completed cell, with a projection after the first completed cell
cost_baseline_first_run: $5.07 for 750 answers
gpu_seconds_per_answer_baseline: 3.94 GPU-seconds per answer (2953.8 H100 seconds / 750 answers, from run_report.json)
driver_location: Instabox VM through vm-run --sh
judging: none in this run

## Measured serving parameters, 2 Dec 2026

modal_app: ap-ezG1jbBBSgYOsawyfGHMGO
weight_load_seconds: 22.71 from the Modal Hugging Face cache volume; no 54 GB download repeated
model_memory_gib: 50.13
gpu_kv_cache_tokens: 262144
vllm_maximum_concurrency_at_32768_tokens: 8.00x
prompt_length_check: exact Qwen tokenizer for every ready prompt; maximum input 25873 tokens, input limit 28672, over-limit rows 0
parallel_requests_first_wave: 32
parallelism_calculation: real mix is mostly below 32768 tokens; the measured K=10/K=100 first-run medians and exact K=20/K=50/K=100 maxima give roughly 20 concurrent sequences in 262144 KV tokens for the planned mix, and 1.5x is about 30, so the first wave uses 32 rather than 64
parallelism_test: 32 produced KV cache use above 90% and preemptions; 24 still preempted; 20 also preempted after a short stable period; 16 is the first steady setting with no new preemptions, so the production wave uses 16
restart_analysis: runs/qwen/restart_analysis1000.json; w24, first w16 and w20 exited 143 from controlled SIGTERM worker-count changes and used 10.12 continuous-H100 wall minutes together (11.85 including the first w32 probe); the server itself was not restarted, and the current final w16 run must not be restarted unless it fails
ready_answer_count_correction: 5250 rows are ready in the 16 built cells; 736 first-run rows have exactly matching evidence and are reused (236 rag_k10, 250 rag_k100, 250 graphrag_k10), so the ready wave needs 4514 new API answers. The remaining 1250 rows wait for fresh HippoRAG and agent retrieval.

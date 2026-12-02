# Qwen answer model on saved MultiHop-RAG evidence

> Use modal for the qwen model. qwen 3.8 27B.

Bhanu's item 3: a second, smaller, open answer model. Only the answer model changes.
Prompts, instructions, retrieved passages and scoring stay exactly as they are. Judging is
done later by another agent; this run stops at exact match and answer-file checks.

model: Qwen/Qwen3.8-27B
model_revision: 37561816e66b5b9153b1b64c10968c18c1e6f4a0
serving: vLLM OpenAI-compatible server on Modal
vllm_image: vllm/vllm-openai:v0.34.0
context_length: 65536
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

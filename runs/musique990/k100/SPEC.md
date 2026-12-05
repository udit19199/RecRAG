# MuSiQue k100 expansion

> Next: on MuSiQue, run HippoRAG 2 and RAPTOR at 100 passages, plus agent picks + fill at 100, same judges.
> Currently graph results are only for K=20

questions: 990, the frozen runs/musique990/questions_rows.json sample
repeats: 1
cells: hipporag/k100, raptor/k100, graphrag/agent_fill100
passages: 100 per question
hipporag_retrieval: one native HippoRAG retrieval call per question with num_to_retrieve=100, reusing the completed k20 index and cached query-time reranking calls where exact
raptor_retrieval: one native RAPTOR retrieval call per question with top_k=100 and `RECRAG_RAPTOR_TOKEN_CAP=0`
agent_fill100: the saved graphrag/agent picks first, then Normal RAG k100 fill, reusing the budget-ladder counterfactual method; no fresh agent search
answer_model: gpt-6-luna
reasoning_effort: medium
answer_route: direct OpenAI flex, matching the completed HippoRAG/RAPTOR k20 cells; estimated answer cost about $2.2 for three cells from the completed Normal RAG k100 unit cost
judges: the same Claude Haiku answer and gold-fact judges as the completed MuSiQue cells
validation: 990 exact question ids per cell, no retrieval errors, 100 passages for RAPTOR/HippoRAG and up to 100 constructed items for agent_fill100, using the established fill semantics (union overlap can leave 98 or 99)
outputs: runs/musique990/cells/{hipporag/k100,raptor/k100,graphrag/agent_fill100}

# Run notes, 5 Dec 2026
retrieval_completed: RAPTOR k100 and HippoRAG k100 each have 990 rows, no retrieval errors, exactly 100 items per question.
hipporag_query_cache: HippoRAG reused exact cached query-time filter calls from k20 for 976 questions; 14 cache misses were re-asked on flex. Retrieval-time metered spend was $0.003808325, almost all those 14 calls and query embeddings.
raptor_token_cap: `RECRAG_RAPTOR_TOKEN_CAP=0`, so the 3500-token cap did not truncate the 100-item cells.
fact_reuse: the established gold-fact reuse logic uses the existing MuSiQue verdict store; identical unordered evidence plus identical gold facts reuses the same Haiku verdict with quote positions re-verified, while every new evidence set is judged fresh.

# Fresh 500: 1000-question MultiHop-RAG summary

Every number is the percent of 250 questions of that type: 125 from the earlier 500 and 125 from the new 500. `missing` means at least one of those two halves is incomplete or not yet judged. Null questions have no gold facts, so they have no retrieval numbers.

## Where the numbers come from

- Earlier 500, K=10 and the agent's normal 10-passage cell: `runs/final500/report.json`, repeat 1.
- Earlier 500, K=20: `runs/budget_ladder/cells/multihop_rag/*/k20`, kept as they are under the 2 Dec decision.
- Earlier 500, K=50 and K=100: `runs/budget_ladder/cells/multihop_rag/*/k50` and `k100`. These earlier K=20/50/100 retrieval rows come from the budget ladder; the new K rows come from separate searches at each K.
- New 500, every K: `runs/fresh500/cells/multihop_rag/*/k10`, `k20`, `k50` and `k100`. New answering is reasoning effort medium; rows already answered at Relay high before that decision stay in those cells.
- Agent graph-off: `runs/nograph` repeat 1 for earlier comparison and temporal questions; slice 6's `graphrag_nograph/earlier250` for earlier inference and null questions; slice 6's `graphrag_nograph/new500` for the new 500.
- Answer judging: exact match first, then Claude Haiku answer verdicts. Gold facts use the frozen Claude Haiku claims and quote-checked fact verdicts.


## Answered right

### Answered right, comparison questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | 82.4 | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Answered right, temporal questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | 82.8 | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Answered right, inference questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | 99.6 | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Answered right, null questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | 91.2 | missing | missing | missing |
| agent graph-off | — | missing | — | — |


## Gold facts ≥50%

### Gold facts ≥50%, comparison questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts ≥50%, temporal questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts ≥50%, inference questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |


## Gold facts ≥75%

### Gold facts ≥75%, comparison questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts ≥75%, temporal questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts ≥75%, inference questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |


## Gold facts 100%

### Gold facts 100%, comparison questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts 100%, temporal questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

### Gold facts 100%, inference questions

| Row | Normal RAG | Agentic Hybrid RAG | RAPTOR | HippoRAG |
|---|---:|---:|---:|---:|
| K=10 | missing | missing | missing | missing |
| K=20 | missing | missing | missing | missing |
| K=50 | missing | missing | missing | missing |
| K=100 | missing | missing | missing | missing |
| agent graph-off | — | missing | — | — |

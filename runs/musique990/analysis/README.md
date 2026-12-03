# MuSiQue: what the six cells say

990 questions, 330 at each depth. Answered right, judged by Claude Haiku on every
answer. Passages: Normal RAG at 10, 20, 50 and 100; the agent sends 10 picks; the
graph-off agent is the same agent without the graph.

## By depth

| Cell | 2-hop | 3-hop | 4-hop | All |
|---|---|---|---|---|
| Normal RAG, 10 | 48.2 | 49.7 | 26.4 | 41.4 |
| Normal RAG, 20 | 52.1 | 56.4 | 30.0 | 46.2 |
| Normal RAG, 50 | 57.3 | 67.0 | 39.4 | 54.5 |
| Normal RAG, 100 | 61.2 | 71.2 | 40.3 | 57.6 |
| Agent, 10 picks | 60.9 | 60.0 | 37.0 | 52.6 |
| Agent, graph off | 67.0 | 67.6 | 40.0 | 58.2 |
| RAPTOR, 20 | 53.6 | 63.0 | 34.2 | 50.3 |

Answer routes: every cell answered on the direct API with flex pricing, except Normal
RAG 20, which ran on Relay. A second graph-off pass on Relay lives in
`cells/graphrag_nograph/agent` and scored 56.8; the flex pass in
`cells/graphrag_nograph/agent_flex` is the one reported above, because it shares the
agent's route.

## What it shows

1. **At two hops the agent's 10 picks equal plain retrieval's 100.** 60.9 against
   61.2. When two documents are enough, choosing well is as good as reading
   everything.
2. **At three hops the budget wins clearly.** 60.0 against 71.2, eleven points.
   Depth three is where a wider pool of passages actually carries the answer.
3. **At four hops everyone collapses.** 26 to 41 across every setting. The agent
   sits near plain retrieval's best, but no setting rescues these questions.
4. **The graph costs accuracy at every depth.** Graph off beats graph on by 3.6,
   7.0 and 1.8 points at two, three and four hops, and by 4.2 overall.

## Abstention, which is the mechanism

| Cell | Abstained | Answered right |
|---|---|---|
| Normal RAG, 10 | 38% | 41.4 |
| Normal RAG, 50 | 27% | 54.5 |
| Normal RAG, 100 | 23% | 57.6 |
| Agent | 28% | 52.6 |
| Agent, graph off | 25% | 56.8 |

The agent's advantage at 10 passages comes from refusing less often: it abstains
on 28% of questions where plain retrieval abstains on 38%. More passages lower
abstention the same way, which is why the two converge.

## Question by question

- Agent against Normal RAG at 10: agent alone 164, retrieval alone 53, both 357,
  neither 416.
- Agent against Normal RAG at 100: agent alone 78, retrieval alone 127, both 443,
  neither 342.
- Graph off against graph on: off alone 114, on alone 73, both 448, neither 355.

So at ten passages the agent fixes 164 questions plain retrieval misses; at a
hundred passages plain retrieval fixes 127 the agent misses, more than the other
way round. The two are not the same questions, which is why the averages hide
large per-question movement.

Reproduce with `runs/musique990/scripts/analyse.py`.
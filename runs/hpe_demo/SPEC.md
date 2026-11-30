# Normal RAG, 10 vs 100 passages, on HPE release notes (30 Nov 2026)

Bhanu Swami's words (passed on by Udit, 30 Nov 2026):
> Take one public HPE document set, about 100–200 documents.
> Write 5–10 questions, each needing two documents, with the answer noted.
> Run Normal RAG with 10 passages and with 100, same answer model.
> Pick the clearest one for the demo: 10 passages fail, 100 get it right.
> We'd present it as an illustration on HPE-style documents, not as a result; the benchmark stays the evidence.

Udit: "Get on with it."

documents: 185, downloaded by runs/hpe_demo/scripts/fetch.py (python3 -I fetch.py ~/Workspace/local/hpe/demo-hpe-docs; reads raw/toc-8100.json there) (AOS-CX 8100 Release Notes, support.hpe.com doc sd00007250en_us; Enhancements, Resolved Issues and Known Issues page of each of 62 versions, 10.13.0005 to 10.18.1002)
questions: 8, each needing two Resolved Issues pages (runs/hpe_demo/questions.json); every symptom phrase checked by text search to appear on exactly the pages listed as gold
setups: Normal RAG top 10; Normal RAG top 100 (same ranked list, cut at 10 or 100)
chunking: benchmark.split_pages, 256 tokens, overlap 20, page title on every chunk (as Normal RAG)
embedding: text-embedding-3-small, 1536 dimensions, llama-index store (rag_retrieval.retrieve)
answer model: gpt-6-luna, reasoning effort medium, NEWS_QA_INSTRUCTION + benchmark_prompt (the MultiHop-RAG answer prompt)
repeats: 3 answer calls per question and setup
scoring: right when the answer contains the noted answer text (accept list); every answer read by hand as well. Not the Haiku judge: this is a demo illustration, not a result.
estimated cost: under $0.20 (about 125k embedding tokens; about 0.75M answer input tokens)
where: Mac (API calls only, one process); index and retrieved passages in ~/Workspace/local/hpe/demo-hpe-docs/ (HPE text stays off the public repo)

## Outcome (30 Nov 2026)

650 chunks. Answer calls: 600,393 input and 4,525 output tokens (about $0.06 at list price).
- 6 of 8 questions: both gold pages in the top 10; right 3/3 with 10 and with 100 passages.
- q7: second gold page (10.13.1020, last_configuration_time) at rank 36. Top 10: 0/3 right ("10.13.1101" once, "Insufficient Information" twice). Top 100: 3/3 "10.13.1020". This is the demo question.
- q5: second gold page at rank 35, yet 3/3 right at 10: it is a pick-one-of-two question, and the 10.13.1010 page alone settles it. Not a demo candidate.
Scoring was first run with a hyphen bug ("memory-exhaustion" missed); right was recomputed from the saved answers, no rerun.

## Live demo page (30 Nov 2026)

`PYTHONPATH=. .venv/bin/streamlit run runs/hpe_demo/scripts/app.py --client.toolbarMode minimal`, then click "Ask both". It runs q7 live: one search for the top 100, the answer model on the first 10 and on all 100, and shows the answer, right or wrong, the rank of each page the answer needs, and the passages sent. It reads the index from ~/Workspace/local/hpe/demo-hpe-docs/work/index (run.py with that WORK_DIR builds it). Each click costs about $0.004.
Recorded run (re-recorded after review feedback, same day): 10 passages "Insufficient Information" (labelled "Couldn't answer"), 100 passages "10.13.1020"; the 10.13.1020 page ranked 36 (37 in an earlier live run) (36 in the batch run: the question embedding is not bit-identical between calls). Video: ~/Workspace/local/hpe/demo-hpe-docs/recording/30-11-2026-hpe-demo-10-vs-100.mp4 (kept off the public repo).

## Three more clips (30 Nov 2026)

Bhanu's request (passed on by Udit), clips 1, 3, 4:
> 1. Which pages were sent (same AOS-CX question). Run it as before, then open 'The 10 passages sent' and 'The 100 passages sent' and scroll so we can see the 10.13.1020 page (rank 36) is missing on the left and present on the right.
> 3. When 10 passages are enough. Pick a single-fact question from the release notes (e.g. which release fixed one specific bug) where both 10 and 100 passages get it right in 3 of 3 runs. Same 10 vs 100 screen.
> 4. When the answer isn't in the documents. A question the 8100 release notes can't answer (e.g. a bug or feature that isn't in them). The right answer is 'Insufficient Information'. Run 3 times each side and tell me the results honestly, even if 100 passages answers when it shouldn't.
> For every clip: No sound, 16:9, same screen layout as the first clip. One question per clip, with the 'Tested 3 times' line on screen. Hold the final frame. Under 30 seconds of screen time.

New questions (questions.json):
- q9, single fact: NTP silently failing to start when REST or Ansible sets "True" instead of "true"; answer 10.13.1190 (one gold page, "mixed-case value", found on exactly one page). First candidate tried; no others needed. 10 passages: 3/3 right; 100 passages: 3/3 right. All six answers "AOS-CX 10.13.1190". The gold page is at rank 3 in both.
- q10, not in the documents: UDLD shutting down a link that still carries traffic both ways; answer "Insufficient Information", no gold pages. `grep -i udld` and "unidirectional" over all 185 docs: 0 hits. UDLD exists on AOS-CX switches, so the question is plausible. 10 passages: 3/3 "Insufficient Information"; 100 passages: 3/3 "Insufficient Information". The 100-passage side did not answer when it should not have.

Runs: `run.py DOCS WORK q9 q10` style (question ids after the two paths); only those ids run and their rows replace the same ids in results.json; other rows stay. The answer model went through Relay (Codex, http://127.0.0.1:8317/v1) by setting RECRAG_CHAT_BASE_URL and RECRAG_CHAT_API_KEY (opt-in, read in rag_retrieval.setup); embeddings stayed on the OpenAI API (OPENAI_API_KEY from .env). The Relay model is the same configured name, gpt-6-luna, but was not served by the OpenAI API, so these two rows are not strictly the same setup as q1-q8. Token counts are in results.json "extra_runs".

Page: `?q=<id>` picks the question (default q7); `&open=1` opens both "passages sent" lists. In those lists the gold pages' passages are green rows with the rank and a check mark. The "Pages the answer needs" block is hidden when there are no gold pages. For q10, an answer other than Insufficient Information shows "Answered, but the release notes don't cover this."
Launch URLs (port 8501): http://localhost:8501/?q=q7&open=1 (clip 1), http://localhost:8501/?q=q9 (clip 3), http://localhost:8501/?q=q10 (clip 4).

## Agentic Hybrid RAG clip (30 Nov 2026)

Same 650 chunks and answer model as the Normal RAG demo. Graph construction used Relay for extraction and OpenAI for embeddings. Neo4j database hpe-demo-aoscx-8100: 3,202 nodes and 10,983 relationships; 184 live extraction calls metered after cache reuse, 369,301 input and 139,325 output tokens, 0 failed calls. Graph artifacts stay in ~/Workspace/local/hpe/demo-hpe-docs/agent/.

`runs/hpe_demo/scripts/agent_run.py run 3` made three saved agent runs through Relay. Outcomes: right, right, couldn't answer. Runs 1 and 2 answered 10.13.1020; run 3 answered Insufficient Information after sending only one of the two needed pages. Saved labels and traces: runs/hpe_demo/agent_results.json. The page is `PYTHONPATH=. .venv/bin/streamlit run runs/hpe_demo/scripts/agent_app.py --server.port 8502 --server.headless true --client.toolbarMode minimal`; the button replays a saved run by default, and `?live=1` runs the agent live.

Recorded clip: ~/Workspace/local/hpe/demo-hpe-docs/recording/30-11-2026-hpe-demo-clip2-agentic-hybrid.mp4, 29.4 seconds, no sound, 16:9. It replays run 1 and ends on the answer 10.13.1020.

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

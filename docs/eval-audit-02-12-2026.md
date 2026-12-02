# Eval pipeline audit — 2 Dec 2026

Scope: `evals/`, `runs/final500`, `runs/heldout400`, `docs/benchmark.md`, `docs/agentic-hybrid-rag.md`, AGENTS.md reporting rules. Read-only; no code or measures changed.

## 1. Error analysis

**Status:** Partly exists, no taxonomy, no human labels.

McNemar analysis (`runs/final500/two_run_analysis/SUMMARY.md:24-46`), Cypher failure counts (7.4% fail, 24.5% empty in AGENTS.md:85-87) and the bias audit (`runs/judge_paper/BIAS_AUDIT.md`) are real, observed failures. What is missing is a failure-category list the judges are built from, and the 200-item human sample is empty: `runs/heldout400/hand_label_sample.json` has `human: null` on all 200 (`insights.json: labeled: 0`).

**Fix:** label the existing 200-item sample (it is already sampled); that one pass serves both error analysis and judge validation.

## 2. Evaluator design

**Status:** Good on the primary measures; one secondary measure conflicts with the locked rules.

- Gold-fact judge is per-fact binary with a quote-located gate (`evals/haiku_fact_judge.py:63-92,411`), reported at ≥50/≥75/100% — matches AGENTS.md:42-60.
- Retrieval recall and QA scoring are code-based (`evals/retrieval_quality.py`, `evals/qa_metrics.py`) — correct choice.
- `evals/retrieval_judge.py` scores answer support 0-3 with **gpt-6-luna** (`:112-132,633-654`, `config.toml:9`). A 0-3 scale next to locked Haiku labels invites the "which judge?" question in review.

**Fix:** keep it as an appendix/exploratory measure, or drop it before the paper; do not mix it into the locked tables.

## 3. Judge validation

**Status:** Model-vs-model only; no human TPR/TNR.

- Opus re-judged 200 facts vs Haiku: agreement 0.98, κ 0.96 (`runs/final500/judge/audit/report.json`). Solid, but two models agreeing is not evidence the judge is right.
- Human audit exists for the held-out run's **answers**: 175 verdicts + evidence reviewed, 11 overrides (`docs/agentic-hybrid-rag.md:560-563`). No equivalent human pass on **facts**, and no sensitivity/specificity anywhere.

**Fix:** from the 200-item sample, 50 stated + 50 missing facts, compute TPR/TNR against your labels. One number in the paper's limitations closes the gap.

## 4. Human review process

**Status:** OK for a research paper, thin for a product.

Reviewers are you only, reading JSONL. No annotation interface. Fine at this scale; note it as a limitation.

## 5. Labeled data

**Status:** Plenty of judged data (14,772 question-runs, 235,428 fact verdicts in `runs/final500/judge/per_question.jsonl`), zero human labels.

251 verdicts carry unverified quotes (`per_question.jsonl`), counted as missing by rule (`haiku_fact_judge.py:84-85`) — correct, no action.

## 6. Pipeline hygiene

**Status:** One open item.

The bias audit's ranked findings (`runs/judge_paper/BIAS_AUDIT.md:5-15`) include the 200/250 tuning overlap and a silent empty-pick failure. The new frozen 500 (`9e745ba2`, 125/type) removes the overlap for future runs, but the empty-pick failure is only fixed if the new runs log it.

**Fix:** confirm the new frozen run records empty picks explicitly; one assertion or log line.

## Top 3, ranked

1. **Human TPR/TNR for the fact judge** — 100 labeled facts from the existing 200-item sample; the only validation number the paper lacks.
2. **One limitations paragraph** stating the fact judge is validated model-vs-model (κ 0.96 vs Opus) plus 175 human-checked answers; do not imply human validation of facts.
3. **Decide the gpt-6-luna 0-3 support measure** — appendix only, or cut; never in the locked tables.

## Skipped on purpose (revisit after the paper)

- Standard RAG measures (context recall/precision, faithfulness, RAGAS-style) — current labels stay as AGENTS.md fixes them.
- Annotation interface (build-review-interface) — no reviewer team; you are the reviewer.
- Synthetic data generation — 500-question frozen sets already exist.

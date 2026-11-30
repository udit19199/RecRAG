"""Live demo: one question, Normal RAG with 10 and with 100 passages.

Usage (repo root):
  PYTHONPATH=. .venv/bin/streamlit run runs/hpe_demo/scripts/app.py --client.toolbarMode minimal

Pick the question with ?q=<id> (default q7). Add &open=1 to open the "passages sent" lists.
"""

import html

import streamlit as st

import rag_retrieval
from runs.hpe_demo.scripts.common import (
    LOCAL, TITLE, ask, gold_ranks, is_right, load_questions, load_runs, load_settings, norm,
)

INDEX = LOCAL / "work/index"

st.set_page_config(page_title="10 vs 100 passages", layout="wide")
st.markdown(
    """<style>
    .lead {font-size: 1.6rem; line-height: 1.4; margin-bottom: 0.3rem}
    .runs {font-size: 1.6rem; font-weight: 600; margin-bottom: 1.2rem}
    .page {font-size: 1.6rem; line-height: 1.4; padding: 0.5rem 0.8rem; border-radius: 0.5rem; margin-bottom: 0.5rem}
    .missing {background: rgba(255, 75, 75, 0.22); border: 2px solid #ff4b4b; font-weight: 700}
    .goldrow {font-size: 1.6rem; line-height: 1.4; padding: 0.5rem 0.8rem; border-radius: 0.5rem; margin: 0.5rem 0;
              background: rgba(33, 195, 84, 0.22); border: 2px solid #21c354; font-weight: 700}
    </style>""",
    unsafe_allow_html=True,
)
st.title("Normal RAG: 10 passages vs 100 passages")
st.markdown(
    '<div class="lead">185 pages of HPE AOS-CX 8100 switch release notes, 62 software versions. '
    "Same search, same answer model, same prompt.</div>",
    unsafe_allow_html=True,
)
DEMO = st.query_params.get("q", "q7")
q = next((x for x in load_questions() if x.id == DEMO), None)
if q is None:
    st.error(f"Unknown question id {DEMO!r}.")
    st.stop()
OPEN = st.query_params.get("open") == "1"
runs = " · ".join(f"{r.passages} passages: right in {r.right} of {len(r.answers)} runs" for r in load_runs(DEMO))
st.markdown(f'<div class="runs">Tested 3 times each: {runs}</div>', unsafe_allow_html=True)

if not (INDEX / "index_store.json").exists():
    st.error(f"No index at {INDEX}. Run runs/hpe_demo/scripts/run.py first.")
    st.stop()

st.markdown(f"#### {q.question}?")

if st.button("Ask both", type="primary"):
    settings = load_settings()
    with rag_retrieval.setup(settings, INDEX, "hpe_release_notes") as tools:
        with st.spinner("Searching the release notes"):
            hits = rag_retrieval.retrieve(
                documents=[], question=q.question, index_dir=INDEX,
                embeddings=tools.embeddings, top_k=100,
            )
        ranks = gold_ranks(q, hits.passages)
        for column, k in zip(st.columns(2, gap="large"), (10, 100)):
            with column:
                st.subheader(f"{k} passages")
                with st.spinner("Answering"):
                    reply = ask(tools.llm, hits.passages[:k], q.question)
                st.markdown(f"## {reply}")
                if is_right(q, reply):
                    st.success("Right")
                elif not q.gold:
                    st.error("Answered, but the release notes don't cover this. The right answer is Insufficient Information.")
                elif "insufficient information" in norm(reply):
                    st.warning(f"Couldn't answer. The release notes say {q.answer}.")
                else:
                    st.error(f"Wrong. The release notes say {q.answer}.")
                if q.gold:
                    st.markdown("**Pages the answer needs**")
                for g, rank in zip(q.gold, ranks):
                    sent = rank is not None and rank <= k
                    where = f"search rank {rank}" if rank else "not in the top 100"
                    st.markdown(
                        f'<div class="page{"" if sent else " missing"}">{"✅" if sent else "❌"} '
                        f'{g.doc}, {where}, {"sent" if sent else "not sent"}</div>',
                        unsafe_allow_html=True,
                    )
                with st.expander(f"The {k} passages sent", expanded=OPEN):
                    for i, p in enumerate(hits.passages[:k], 1):
                        head, _, body = p.partition("\n")
                        title, snippet = head.removeprefix(TITLE), " ".join(body.split())[:180]
                        if i in ranks:
                            st.markdown(
                                f'<div class="goldrow">{i}. {html.escape(title)} ✅ {html.escape(snippet)}…</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(f"**{i}. {title}** {snippet}…")

"""Demo page: Agentic Hybrid RAG on the same question as app.py.

Usage (repo root):
  PYTHONPATH=. .venv/bin/streamlit run runs/hpe_demo/scripts/agent_app.py --client.toolbarMode minimal
  ...?run=2    replay saved run 2 (default: the first run with the most common outcome)
  ...?live=1   run the agent live instead (needs Neo4j and Relay running)

The button replays a run saved in runs/hpe_demo/agent_results.json by agent_run.py.
The agent picks evidence; unused slots are filled by similarity.
"""

import html
import json
import time
from collections import Counter

import streamlit as st

from runs.hpe_demo.scripts.common import HERE, load_questions

DEMO = "q7"
SEARCH_SHOWN = 5

st.set_page_config(page_title="Agentic Hybrid RAG", layout="wide")
st.markdown(
    """<style>
    .lead {font-size: 1.6rem; line-height: 1.4; margin-bottom: 0.3rem}
    .runs {font-size: 1.6rem; font-weight: 600; margin-bottom: 1.2rem}
    .page {font-size: 1.6rem; line-height: 1.4; padding: 0.5rem 0.8rem; border-radius: 0.5rem; margin-bottom: 0.5rem}
    .missing {background: rgba(255, 75, 75, 0.22); border: 2px solid #ff4b4b; font-weight: 700}
    .search {font-size: 1.3rem; line-height: 1.4; padding: 0.5rem 0.8rem; border-radius: 0.5rem;
             margin-bottom: 0.5rem; border: 1px solid rgba(128, 128, 128, 0.45)}
    .search code {font-size: 1.05rem; white-space: pre-wrap; word-break: break-word}
    .hit {font-size: 1.15rem; line-height: 1.5; margin-left: 0.4rem}
    .sent {font-size: 1.25rem; line-height: 1.45}
    </style>""",
    unsafe_allow_html=True,
)

if not (HERE / "agent_results.json").exists():
    st.error("No agent_results.json. Run runs/hpe_demo/scripts/agent_run.py first.")
    st.stop()
saved = json.loads((HERE / "agent_results.json").read_text())
runs = saved["runs"]
q = next(x for x in load_questions() if x.id == DEMO)


def default_run() -> int:
    top = Counter(r["outcome"] for r in runs).most_common(1)[0][0]
    return next(r["run"] for r in runs if r["outcome"] == top)


def hit(result: dict) -> str:
    if result.get("version"):
        where = f'{result.get("version")} · {result.get("section")}'
    else:
        where = "passage" if result.get("kind") == "passage" else "graph row"
    return f'{where} {"✅" if result.get("gold") else ""}'


def show_outcome(answer: str, outcome: str) -> None:
    st.markdown(f"## {answer}")
    if outcome == "right":
        st.success("Right")
    elif outcome == "couldnt_answer":
        st.warning(f"Couldn't answer. The release notes say {q.answer}.")
    else:
        st.error(f"Wrong. The release notes say {q.answer}.")


def show_run(run: dict, pause: float) -> None:
    left, right = st.columns(2, gap="large")
    searches = run["searches"]
    each = min(3.0, 12.0 / max(len(searches), 1)) * pause
    with left:
        st.subheader(f"The agent's {len(searches)} searches")
        for search in searches:
            time.sleep(each)
            query = search["query"] or ""
            lines = [f'<b>{search["n"]}. {search["tool"]}</b>']
            if search["tool"] == "cypher_search":
                lines.append(f'<code>{html.escape(search.get("cypher", query)[:220])}</code>')
                lines.append(f'<span class="hit">{len(search["results"])} graph rows</span>')
            else:
                lines.append(f'<i>{html.escape(query)}</i>')
                lines += [f'<div class="hit">{hit(r)}</div>' for r in search["results"][:SEARCH_SHOWN]]
            st.markdown(f'<div class="search">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
    with right:
        time.sleep(each)
        st.subheader("The 10 evidence items sent")
        st.markdown(
            '<div class="sent">' + "<br>".join(f'{p["rank"]}. {hit(p)} {"(agent pick)" if p.get("picked_by_agent") else "(fill)"}' for p in run["sent"]) + "</div>",
            unsafe_allow_html=True,
        )
        time.sleep(2 * pause)
        st.markdown("**Pages the answer needs**")
        for g in run["gold"]:
            st.markdown(
                f'<div class="page{"" if g["sent"] else " missing"}">{"✅" if g["sent"] else "❌"} '
                f'{g["doc"].split(":")[0]}, {"sent" if g["sent"] else "not sent"}</div>',
                unsafe_allow_html=True,
            )
        time.sleep(2 * pause)
        show_outcome(run["answer"], run["outcome"])


st.title("Agentic Hybrid RAG: the agent on the same question")
st.markdown(
    '<div class="lead">The same 185 pages, the same answer model. The agent chooses its own searches '
    "and picks evidence; unused slots are filled by similarity.</div>",
    unsafe_allow_html=True,
)
wins = sum(r["right"] for r in runs)
st.markdown(
    f'<div class="runs">Tested {len(runs)} times: agent right in {wins} of {len(runs)} runs</div>',
    unsafe_allow_html=True,
)
st.markdown(f"#### {q.question}?")

live = st.query_params.get("live") == "1"
number = int(st.query_params.get("run", default_run()))
if st.button("Run the agent", type="primary"):
    if live:
        import runs.hpe_demo.scripts.agent_run as agent_run

        settings = agent_run.load_settings()
        schema = (agent_run.WORK / "graph.schema").read_text()
        rag = agent_run.make_rag()
        client, llm = agent_run.answer_llm(settings)
        try:
            with st.spinner("The agent is searching"):
                run = agent_run.agent_once(rag, llm, q, schema, settings)
        finally:
            rag.close()
            client.close()
        for i, s in enumerate(run["searches"], 1):
            s["n"] = i
        show_run(run, pause=0)
    else:
        run = next(r for r in runs if r["run"] == number)
        st.caption(f"Replaying saved run {number} of {len(runs)}.")
        show_run(run, pause=1.0)

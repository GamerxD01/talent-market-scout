"""Minimal web UI:  streamlit run app.py

Same graph as the CLI. When the run pauses (interrupt), the questions appear as
a form; submitting resumes the same thread with Command(resume=...).
"""

from __future__ import annotations

import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from scout.__main__ import _describe
from scout.graph import build_graph, default_store
from scout.render import render_markdown

load_dotenv()
st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")


@st.cache_resource
def get_graph():
    # cached for the whole server process, so the MemorySaver keeps paused threads
    return build_graph(store=default_store())


graph = get_graph()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("pending", None)
ss.setdefault("log", [])
ss.setdefault("done", False)


def advance(payload) -> None:
    """Run the graph until it pauses or finishes."""
    config = {"configurable": {"thread_id": ss.thread_id}, "recursion_limit": 60}
    ss.pending = None
    with st.status("Agent running…", expanded=True) as status:
        for chunk in graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    ss.pending = update[0].value
                else:
                    line = _describe(node, update)
                    ss.log.append(line)
                    st.write("✓ " + line)
        status.update(label="Paused for your input" if ss.pending else "Done", state="complete")
    ss.done = ss.pending is None


st.title("🔎 Talent Market Scout")
st.caption("Hiring request → live job postings → evidence-backed market brief")

with st.sidebar:
    auto_approve = st.toggle("Auto-approve search plan", value=True)
    user_id = st.text_input("User id (remembers your country/currency)", value="default")
    if ss.thread_id:
        st.caption(f"thread_id: `{ss.thread_id}`")

with st.form("request"):
    request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  ·  Engineer, Texas")
    start = st.form_submit_button("Run agent", type="primary")
if start and request.strip():
    ss.thread_id, ss.log, ss.done = uuid.uuid4().hex[:8], [], False
    advance({"raw_request": request, "auto_approve": auto_approve, "user_id": user_id})

if ss.log and (ss.pending or ss.done):
    with st.expander("Run log", expanded=False):
        st.code("\n".join(ss.log), language=None)

pending = ss.pending
if pending and pending.get("type") == "clarify":
    st.subheader(f"The agent has a question (round {pending['round']})")
    with st.form("clarify"):
        answers = [st.text_input(q, key=f"q{pending['round']}_{i}") for i, q in enumerate(pending["questions"])]
        if st.form_submit_button("Answer and resume", type="primary"):
            advance(Command(resume=" | ".join(a.strip() or "no preference" for a in answers)))
            st.rerun()

elif pending and pending.get("type") == "approve_plan":
    plan = pending["plan"]
    st.subheader("Approve the search plan")
    with st.form("plan"):
        titles = st.text_input("Title variants (separate with |)", " | ".join(plan["title_variants"]))
        where = st.text_input("Where (empty = whole country)", plan["where"])
        days = st.number_input("Max days old", 1, 365, plan["max_days_old"])
        if st.form_submit_button("Approve and fetch", type="primary"):
            edits = {"title_variants": [t.strip() for t in titles.split("|") if t.strip()], "where": where, "max_days_old": int(days)}
            advance(Command(resume={"approved": True, "edits": edits}))
            st.rerun()

if ss.done and ss.thread_id:
    values = graph.get_state({"configurable": {"thread_id": ss.thread_id}}).values
    brief = values.get("brief")
    if brief:
        md = render_markdown(brief)
        st.markdown(md, unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download brief.md", md, "brief.md")
        c2.download_button("Download brief.json", brief.model_dump_json(indent=2), "brief.json")

# Minimal Streamlit web UI. It handles both pauses (clarifying questions + plan review).
# Run locally:  streamlit run app.py

import json
import os
import uuid

import streamlit as st

# On Streamlit Cloud, API keys live in "Secrets". Copy them into environment variables
# BEFORE importing src (src/config.py reads the environment when it is imported).
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except Exception:
    pass  # no secrets file locally -> .env is used instead

from langgraph.types import Command

from src.config import MAX_CONCURRENCY
from src.graph import build_graph, get_pending_interrupt
from src.llm import fallback_used

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")


@st.cache_resource
def get_app():
    # One compiled graph for the whole app -> one checkpointer (pauses) and one store (memory)
    return build_graph()


app = get_app()
ss = st.session_state
ss.setdefault("thread_id", None)
ss.setdefault("error", "")


def run_config():
    return {"configurable": {"thread_id": ss.thread_id, "user_id": ss.user_id},
            "max_concurrency": MAX_CONCURRENCY}


def run_graph(graph_input):
    ss.error = ""
    try:
        with st.spinner("Agent is working... (fetching postings and analysing can take 30-90 seconds)"):
            app.invoke(graph_input, run_config())
    except Exception as error:
        ss.error = f"{type(error).__name__}: {error}"
    st.rerun()


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Settings")
    ss.user_id = st.text_input("User id (for saved preferences)", value=ss.get("user_id", "demo"))
    review_plan = st.toggle("Let me approve / edit the search plan", value=True)
    saved = app.store.get(("preferences", ss.user_id), "settings")
    st.caption("Long-term memory (LangGraph Store):")
    st.json(saved.value if saved else {"saved": "nothing yet"})
    if st.button("Start a new run", use_container_width=True):
        ss.thread_id = None
        st.rerun()
    st.caption("Graph: intake → clarify? → plan → review → fetch (tool) → enough? → "
               "batches (Send) → merge → brief → save")

st.title("🔎 Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed talent market brief from real job postings (Adzuna).")

if ss.error:
    st.error(f"Something went wrong: {ss.error}")

# ---------------- 1. New request ----------------
if ss.thread_id is None:
    with st.form("request_form"):
        request = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  or  Engineer, Texas")
        st.caption("Add optional details if you like: seniority, remote / on-site, currency.")
        submitted = st.form_submit_button("Run agent", type="primary")
    if submitted and request.strip():
        ss.thread_id = str(uuid.uuid4())
        run_graph({"raw_request": request.strip(), "review_plan_enabled": review_plan})
    st.stop()

# ---------------- 2. Paused? Show the right form ----------------
pending = get_pending_interrupt(app, run_config())

if pending and pending["type"] == "clarify":
    st.info(f"🤔 The request is ambiguous. Please answer (round {pending['round']}):")
    with st.form("clarify_form"):
        answers = [st.text_input(q, key=f"q_{pending['round']}_{i}") for i, q in enumerate(pending["questions"])]
        if st.form_submit_button("Send answers", type="primary"):
            run_graph(Command(resume=answers))
    st.stop()

if pending and pending["type"] == "plan_review":
    plan = pending["plan"]
    st.info("📋 Review the search plan before the agent fetches postings.")
    with st.form("plan_form"):
        titles = st.text_input("Title variants (comma separated)", value=", ".join(plan["title_variants"]))
        location = st.text_input(f"Location (empty = whole country) · country: {plan['country_code']}",
                                 value=plan["location"])
        days = st.number_input("Only postings from the last N days", 7, 90, int(plan["max_days_old"]))
        target = st.number_input("Target number of postings", 25, 300, int(plan["target_postings"]), step=25)
        col1, col2 = st.columns(2)
        approve = col1.form_submit_button("✅ Approve plan", type="primary")
        edit = col2.form_submit_button("✏️ Use my edits")
    if approve:
        run_graph(Command(resume={"action": "approve"}))
    if edit:
        run_graph(Command(resume={"action": "edit", "plan": {
            "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
            "location": location.strip(), "max_days_old": int(days), "target_postings": int(target)}}))
    st.stop()

# ---------------- 3. Finished: show the brief ----------------
state = app.get_state(run_config()).values
brief = state.get("brief")
if not brief:
    st.warning("The run did not finish. Start a new run.")
    st.stop()

if fallback_used(state.get("trace", [])):
    st.warning("Some LLM steps failed and used a fallback, so this brief may be weaker than normal. "
               "Check the trace below and run `python main.py --check`.")

k = brief["key_numbers"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hiring outlook", brief["hiring_outlook"]["rating"])
c2.metric("Postings analysed", k["postings_analysed"])
c3.metric(f"Median salary ({k['salary_currency']}/yr)", f"{k['salary_median']:,}" if k["salary_median"] else "n/a")
c4.metric("Pay disclosed", f"{k['pay_disclosure_pct']}%")

d1, d2 = st.columns(2)
d1.download_button("⬇️ Download brief.json", json.dumps(brief, indent=2, ensure_ascii=False),
                   file_name="brief.json", mime="application/json")
d2.download_button("⬇️ Download brief.md", state["brief_markdown"], file_name="brief.md", mime="text/markdown")

st.markdown(state["brief_markdown"])

with st.expander("How the agent got here (step-by-step trace)"):
    for i, step in enumerate(state.get("trace", []), 1):
        st.write(f"{i}. {step}")
with st.expander("Raw JSON"):
    st.json(brief, expanded=False)

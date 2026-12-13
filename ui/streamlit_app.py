"""Minimal web UI that handles the human-in-the-loop pause.

Run with:  streamlit run ui/streamlit_app.py

The interesting part is not the widgets -- it is that a web UI makes the
interrupt/resume contract explicit. Streamlit re-runs this whole script on every
interaction, so the agent's position in the graph cannot live in a Python
variable. It lives in the checkpointer, keyed by ``thread_id``, which is the
only thing we keep in ``st.session_state``.

That is exactly why LangGraph's interrupt model works for a web app: the pause
is durable state, not a blocked function call.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Make `app` importable when Streamlit runs this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.config import settings  # noqa: E402
from app.graph import build_graph  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon="•", layout="centered")


@st.cache_resource
def get_graph():
    """One compiled graph per server process, so the checkpointer persists."""
    return build_graph()


def reset() -> None:
    for key in ("thread_id", "pending", "result", "request"):
        st.session_state.pop(key, None)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("Configuration")
    st.caption(f"**Jobs provider:** `{settings.jobs_provider}`")
    st.caption(f"**Model:** `{settings.llm_model}`")
    st.caption(f"**Min postings:** {settings.min_postings} · **Batch:** {settings.batch_size}")
    st.caption(f"**Broaden retries:** {settings.max_broaden_retries}")
    st.caption(f"**Plan approval pause:** {'on' if settings.enable_plan_approval else 'off'}")
    user_id = st.text_input("User id (for remembered preferences)", value="default")
    st.divider()
    if st.button("Start over", use_container_width=True):
        reset()
        st.rerun()
    if st.session_state.get("thread_id"):
        st.caption(f"thread_id: `{st.session_state['thread_id'][:8]}…`")

st.title("Talent Market Scout")
st.caption(
    "Turns a hiring request into an evidence-backed market brief. "
    "Pauses to ask you questions when the request is ambiguous."
)

graph = get_graph()

# ---------------------------------------------------------------------------
# 1. Take the request
# ---------------------------------------------------------------------------

if "thread_id" not in st.session_state:
    with st.form("request_form"):
        request = st.text_input(
            "Hiring request",
            placeholder="Data Analyst, Bangalore",
            help="Role and location. Add seniority or work mode if you have a preference.",
        )
        examples = st.radio(
            "Or try an example",
            options=[
                "—",
                "Data Analyst, Bangalore",
                "Engineer, Texas",
                "Quantum Computing Researcher, Pune",
            ],
            horizontal=False,
            help=(
                "The first goes straight through. The second triggers the clarifying "
                "pause. The third is a niche role that exercises the broaden-and-retry loop."
            ),
        )
        submitted = st.form_submit_button("Build the brief", type="primary")

    if submitted:
        chosen = request.strip() or (examples if examples != "—" else "")
        if not chosen:
            st.warning("Enter a hiring request, or pick an example.")
            st.stop()
        thread_id = str(uuid.uuid4())
        st.session_state["thread_id"] = thread_id
        st.session_state["request"] = chosen
        config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
        with st.spinner("Searching the market…"):
            result = graph.invoke(
                {"raw_request": chosen, "thread_user_id": user_id}, config=config
            )
        st.session_state["result"] = result
        st.session_state["pending"] = (
            result["__interrupt__"][0].value if "__interrupt__" in result else None
        )
        st.rerun()
    st.stop()

config = {
    "configurable": {"thread_id": st.session_state["thread_id"], "user_id": user_id}
}
st.info(f"Request: **{st.session_state.get('request', '')}**")

# ---------------------------------------------------------------------------
# 2. Handle a pause
# ---------------------------------------------------------------------------

pending = st.session_state.get("pending")

if pending and pending.get("type") == "clarifying_questions":
    st.warning(pending.get("reason", "The agent needs clarification."))
    with st.form("clarify_form"):
        answers: dict[str, str] = {}
        for question in pending.get("questions", []):
            suggestions = question.get("suggested_answers") or []
            label = question["question"]
            if suggestions:
                picked = st.selectbox(
                    label,
                    options=[*suggestions, "Other (type below)"],
                    help=question.get("why"),
                    key=f"sel_{question['id']}",
                )
                typed = st.text_input(
                    "…or type your own",
                    key=f"txt_{question['id']}",
                    label_visibility="collapsed",
                    placeholder="Type a different answer",
                )
                answers[question["id"]] = typed.strip() or (
                    "" if picked.startswith("Other") else picked
                )
            else:
                answers[question["id"]] = st.text_input(
                    label, help=question.get("why"), key=f"txt_{question['id']}"
                ).strip()
        resume = st.form_submit_button("Continue", type="primary")

    if resume:
        with st.spinner("Resuming where the agent paused…"):
            result = graph.invoke(Command(resume=answers), config=config)
        st.session_state["result"] = result
        st.session_state["pending"] = (
            result["__interrupt__"][0].value if "__interrupt__" in result else None
        )
        st.rerun()
    st.stop()

if pending and pending.get("type") == "plan_approval":
    st.warning("Review the search plan before the agent spends API calls on it.")
    plan = pending.get("plan", {})
    with st.form("plan_form"):
        titles = st.text_input(
            "Title variants (comma separated)", value=", ".join(plan.get("title_variants", []))
        )
        location = st.text_input("Location", value=plan.get("location_query", ""))
        days = st.number_input(
            "Days old", min_value=1, max_value=365, value=int(plan.get("days_old", 30))
        )
        st.caption(plan.get("rationale", ""))
        col_a, col_b = st.columns(2)
        approve = col_a.form_submit_button("Approve as-is", type="primary")
        amend = col_b.form_submit_button("Use my edits")

    if approve or amend:
        payload: dict = {"approved": True}
        if amend:
            payload = {
                "approved": False,
                "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                "location_query": location.strip(),
                "days_old": int(days),
            }
        with st.spinner("Fetching postings…"):
            result = graph.invoke(Command(resume=payload), config=config)
        st.session_state["result"] = result
        st.session_state["pending"] = (
            result["__interrupt__"][0].value if "__interrupt__" in result else None
        )
        st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# 3. Show the brief
# ---------------------------------------------------------------------------

result = st.session_state.get("result") or {}
brief = result.get("brief")
markdown = result.get("brief_markdown", "")

if brief is None:
    st.error("No brief was produced. See the run log below.")
else:
    outlook = brief.hiring_outlook
    colour = {"Favourable": "green", "Competitive": "orange", "Hard to fill": "red"}
    st.subheader(f"{brief.role} — {brief.location}")
    st.markdown(f":{colour.get(outlook.verdict, 'blue')}[**{outlook.verdict}**] — {outlook.reason}")

    a = brief.analysis
    if a:
        c1, c2, c3 = st.columns(3)
        c1.metric("Relevant postings", a.relevant_postings)
        c2.metric(
            "Median pay",
            f"{a.salary.currency or ''} {a.salary.median:,.0f}" if a.salary.median else "n/a",
        )
        c3.metric("Pay disclosure", f"{a.salary.disclosure_rate:.0%}")

    tab_brief, tab_json, tab_log = st.tabs(["Brief", "JSON", "Run log"])
    with tab_brief:
        st.markdown(markdown)
        st.download_button(
            "Download brief.md", markdown, file_name="brief.md", mime="text/markdown"
        )
    with tab_json:
        payload = brief.model_dump_json(indent=2)
        st.code(payload, language="json")
        st.download_button(
            "Download brief.json", payload, file_name="brief.json", mime="application/json"
        )
    with tab_log:
        for line in result.get("run_log", []):
            st.text(f"• {line}")
        if result.get("tool_calls_made"):
            st.caption("Jobs API tool calls")
            for call in result["tool_calls_made"]:
                st.text(f"  → {call}")

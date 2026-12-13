"""The LangGraph StateGraph.

Shape of the graph:

    START
      v
    intake_request
      v
    assess_ambiguity
      |--(ambiguous)--> clarify_with_user  [interrupt #1]
      |                      v
      '--(clear)----------> plan_search
                              |--(approval on)--> approve_plan  [interrupt #2]
                              |                       v
                              '--(approval off)---> gather_postings  [tool calling]
                                                        |
                              .--(too few + retries left)'
                              v                         |
                        broaden_search ---------------->|  (loops back to fetch)
                                                        |
                                           (enough, or retries used up)
                                                        v
                                        Send(analyse_batch) x N   [parallel]
                                                        v
                                                 merge_findings
                                                        v
                                                  write_brief
                                                        v
                                                 render_markdown
                                                        v
                                                       END

The two decisions the assessment asks for are both conditional edges here, and
both read a value that a node already placed in state -- the edge functions
themselves contain no model calls and no I/O, so routing is deterministic and
cheap to reason about in a trace.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.config import settings
from app.memory import get_store
from app.nodes.analyse import analyse_batch, fan_out_batches, merge_findings
from app.nodes.brief import write_brief
from app.nodes.clarify import approve_plan, clarify_with_user
from app.nodes.fetch import gather_postings
from app.nodes.intake import assess_ambiguity, intake_request
from app.nodes.plan import broaden_search, plan_search
from app.render import brief_to_markdown
from app.state import ScoutState

# ---------------------------------------------------------------------------
# Checkpoint serialisation
# ---------------------------------------------------------------------------
#
# Our state holds Pydantic models, so the checkpointer has to serialise them.
# LangGraph's default is permissive -- it will deserialise *any* type and only
# warns -- which is a code-execution risk if anything untrusted can write to the
# checkpoint store. We pin an explicit allowlist of our own models instead, so
# the saver round-trips exactly what we put in it and nothing else.
_ALLOWED_CHECKPOINT_TYPES = tuple(
    ("app.schemas", name)
    for name in (
        "HiringRequest", "ClarifyingQuestion", "AmbiguityVerdict", "SearchPlan",
        "Posting", "PostingFacts", "BatchFindings", "SkillCount", "EmployerCount",
        "SalarySummary", "MergedAnalysis", "Insight", "Recommendations",
        "HiringOutlook", "RunNotes", "MarketBrief", "BriefNarrative",
    )
)


def make_checkpointer() -> MemorySaver:
    """In-memory checkpointer with a locked-down serialiser.

    ``MemorySaver`` is fine for this assessment -- the pause and resume happen
    inside one process. Swap it for ``SqliteSaver`` or ``PostgresSaver`` and a
    paused run survives a restart, which is what a deployed version needs.
    """
    return MemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_CHECKPOINT_TYPES)
    )


# ---------------------------------------------------------------------------
# Terminal node
# ---------------------------------------------------------------------------


def render_markdown(state: ScoutState) -> dict:
    """Render the brief to Markdown. Pure function of the brief."""
    brief = state.get("brief")
    if brief is None:
        return {"brief_markdown": "# No brief was produced\n"}
    return {"brief_markdown": brief_to_markdown(brief)}


# ---------------------------------------------------------------------------
# Routing decision 1: clarify or skip
# ---------------------------------------------------------------------------


def needs_clarification(state: ScoutState) -> str:
    """Pause only when ``assess_ambiguity`` said so and we have questions to ask."""
    verdict = state.get("ambiguity")
    questions = state.get("clarifying_questions") or []
    if verdict is not None and verdict.is_ambiguous and questions:
        return "clarify_with_user"
    return "plan_search"


# ---------------------------------------------------------------------------
# Optional routing: second pause on the search plan
# ---------------------------------------------------------------------------


def needs_plan_approval(state: ScoutState) -> str:
    if settings.enable_plan_approval and not state.get("plan_approved", False):
        return "approve_plan"
    return "gather_postings"


# ---------------------------------------------------------------------------
# Routing decision 2: enough postings, or broaden and fetch again
# ---------------------------------------------------------------------------


def enough_postings(state: ScoutState) -> str | list[Send]:
    """Either loop back to broaden the search, or fan out into batch analysis.

    Returning ``Send`` objects straight from the routing function is what lets
    one conditional edge express both "retry" and "fan out into N parallel
    analysis nodes" without an extra hop.
    """
    postings = state.get("postings") or []
    attempts = state.get("fetch_attempts", 0)
    retries_used = max(attempts - 1, 0)

    if len(postings) < settings.min_postings and retries_used < settings.max_broaden_retries:
        return "broaden_search"

    # Either we have enough, or we have exhausted the retry budget. Continue
    # with what we have -- the brief will say so in its run notes.
    return fan_out_batches(state)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_graph(checkpointer=None, store=None):
    """Compile the graph.

    ``checkpointer`` is required for the interrupts: without it, LangGraph has
    nowhere to save the paused state and ``Command(resume=...)`` has nothing to
    resume. ``MemorySaver`` is enough for this assessment; a real deployment
    would use the Postgres or SQLite saver so a pause survives a restart.

    ``store`` is the cross-thread preference memory (stretch goal).
    """
    builder = StateGraph(ScoutState)

    builder.add_node("intake_request", intake_request)
    builder.add_node("assess_ambiguity", assess_ambiguity)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("gather_postings", gather_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("merge_findings", merge_findings)
    builder.add_node("write_brief", write_brief)
    builder.add_node("render_markdown", render_markdown)

    builder.add_edge(START, "intake_request")
    builder.add_edge("intake_request", "assess_ambiguity")

    # Decision 1
    builder.add_conditional_edges(
        "assess_ambiguity",
        needs_clarification,
        {"clarify_with_user": "clarify_with_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_with_user", "plan_search")

    # Optional second pause
    builder.add_conditional_edges(
        "plan_search",
        needs_plan_approval,
        {"approve_plan": "approve_plan", "gather_postings": "gather_postings"},
    )
    builder.add_edge("approve_plan", "gather_postings")

    # Decision 2 (also performs the Send fan-out)
    builder.add_conditional_edges(
        "gather_postings",
        enough_postings,
        ["broaden_search", "analyse_batch", "merge_findings"],
    )
    builder.add_edge("broaden_search", "gather_postings")

    builder.add_edge("analyse_batch", "merge_findings")
    builder.add_edge("merge_findings", "write_brief")
    builder.add_edge("write_brief", "render_markdown")
    builder.add_edge("render_markdown", END)

    return builder.compile(
        checkpointer=checkpointer or make_checkpointer(),
        store=store or get_store(),
    )


def graph_mermaid() -> str:
    """Mermaid source for the README diagram."""
    return build_graph().get_graph().draw_mermaid()


# A module-level instance for `langgraph dev` / LangGraph Studio.
graph = build_graph()

"""End-to-end graph tests, run against the offline stub model and mock jobs API.

These prove the *mechanics* the assessment asks for, without needing a key:

* the clear request skips the pause
* the ambiguous request pauses, and resuming with Command(resume=...) continues
  from the same point on the same thread
* the broaden-and-retry loop fires at most twice and then continues anyway
* the de-duplication reducer holds across repeated fetches
"""

from __future__ import annotations

import os
import uuid

import pytest

# Must be set before app.config is imported anywhere.
os.environ.setdefault("LLM_MODEL", "stub:offline")
os.environ.setdefault("LLM_FALLBACK_MODEL", "stub:offline")
os.environ.setdefault("JOBS_PROVIDER", "mock")

from langgraph.types import Command  # noqa: E402

from app.graph import build_graph, enough_postings, needs_clarification  # noqa: E402
from app.schemas import AmbiguityVerdict, ClarifyingQuestion, Posting  # noqa: E402
from app.state import merge_postings  # noqa: E402


@pytest.fixture()
def graph():
    return build_graph()


def _config() -> dict:
    return {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "pytest"}}


# --- the de-duplication reducer ---------------------------------------------


def test_merge_postings_drops_duplicates_across_fetches() -> None:
    first = [
        Posting(id="1", title="Data Analyst", company="Acme", location="Bangalore, Karnataka"),
        Posting(id="2", title="Business Analyst", company="Acme", location="Bangalore"),
    ]
    # Same vacancy, different API id and different whitespace -- a real duplicate.
    second = [
        Posting(id="99", title="data  analyst", company="ACME", location="Bangalore, Karnataka"),
        Posting(id="3", title="Analytics Analyst", company="Globex", location="Bangalore"),
    ]
    merged = merge_postings(first, second)
    assert len(merged) == 3
    assert {p.id for p in merged} == {"1", "2", "3"}


def test_merge_postings_handles_empty_sides() -> None:
    assert merge_postings([], []) == []
    one = [Posting(id="1", title="X", company="Y", location="Z")]
    assert merge_postings(one, []) == one
    assert merge_postings([], one) == one


# --- routing functions in isolation -----------------------------------------


def test_needs_clarification_requires_both_a_verdict_and_questions() -> None:
    assert needs_clarification({}) == "plan_search"
    assert (
        needs_clarification({"ambiguity": AmbiguityVerdict(is_ambiguous=False)}) == "plan_search"
    )
    # Ambiguous but no questions to ask -> do not pause with an empty form.
    assert (
        needs_clarification(
            {"ambiguity": AmbiguityVerdict(is_ambiguous=True), "clarifying_questions": []}
        )
        == "plan_search"
    )
    assert (
        needs_clarification(
            {
                "ambiguity": AmbiguityVerdict(is_ambiguous=True),
                "clarifying_questions": [
                    ClarifyingQuestion(id="q", question="Which one?", why="scope")
                ],
            }
        )
        == "clarify_with_user"
    )


def test_enough_postings_stops_retrying_after_the_budget(monkeypatch) -> None:
    from app.config import settings

    thin = {"postings": [], "fetch_attempts": 1, "hiring_request": None}
    # One attempt made, retries remaining -> broaden.
    assert enough_postings(thin) == "broaden_search"

    # Retry budget exhausted -> continue regardless (routes into analysis).
    exhausted = dict(thin, fetch_attempts=settings.max_broaden_retries + 1)
    assert enough_postings(exhausted) == "merge_findings"


# --- full runs ----------------------------------------------------------------


def test_clear_request_runs_straight_through(graph) -> None:
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "thread_user_id": "pytest"},
        config=_config(),
    )
    assert "__interrupt__" not in result, "a clear request must not pause"
    brief = result["brief"]
    assert brief.role == "Data Analyst"
    assert brief.hiring_outlook.verdict in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.insights
    assert brief.run_notes.questions_asked == []
    assert result["brief_markdown"].startswith("# Talent Market Brief")


def test_ambiguous_request_pauses_then_resumes_on_the_same_thread(graph) -> None:
    config = _config()
    first = graph.invoke(
        {"raw_request": "Engineer, Texas", "thread_user_id": "pytest"}, config=config
    )

    assert "__interrupt__" in first, "an ambiguous request must pause"
    payload = first["__interrupt__"][0].value
    assert payload["type"] == "clarifying_questions"
    assert 1 <= len(payload["questions"]) <= 3

    answers = {q["id"]: "software" if q["id"] == "discipline" else "Austin" for q in payload["questions"]}
    second = graph.invoke(Command(resume=answers), config=config)

    assert "__interrupt__" not in second
    brief = second["brief"]
    # The answers actually changed the search.
    assert "Software" in brief.role
    assert brief.location == "Austin"
    assert brief.run_notes.questions_asked
    assert brief.run_notes.answers_given


def test_resuming_the_wrong_thread_does_not_leak_state(graph) -> None:
    """Two concurrent requests must not see each other's pause."""
    config_a, config_b = _config(), _config()
    graph.invoke({"raw_request": "Engineer, Texas", "thread_user_id": "a"}, config=config_a)
    result_b = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "thread_user_id": "b"}, config=config_b
    )
    assert "__interrupt__" not in result_b
    assert result_b["brief"].role == "Data Analyst"


def test_niche_role_broadens_twice_then_continues(graph) -> None:
    result = graph.invoke(
        {"raw_request": "Quantum Computing Researcher, Pune", "thread_user_id": "pytest"},
        config=_config(),
    )
    assert "__interrupt__" not in result
    brief = result["brief"]
    # Three fetch attempts = initial + exactly two broaden retries.
    assert brief.run_notes.fetch_attempts == 3
    assert len(brief.run_notes.broadened) >= 1
    # And it still produced a brief rather than giving up.
    assert brief.summary
    assert brief.hiring_outlook.verdict == "Hard to fill"


def test_vague_clarifying_answer_is_recorded_as_an_assumption(graph) -> None:
    config = _config()
    first = graph.invoke(
        {"raw_request": "Engineer, Texas", "thread_user_id": "pytest"}, config=config
    )
    payload = first["__interrupt__"][0].value
    answers = {q["id"]: "not sure" for q in payload["questions"]}
    second = graph.invoke(Command(resume=answers), config=config)

    assert "__interrupt__" not in second, "a vague answer must not trigger a second pause"
    assumptions = second["brief"].run_notes.assumptions
    assert any("No usable answer" in a for a in assumptions)


def test_brief_numbers_match_the_analysis_block(graph) -> None:
    """Every insight's support count must be consistent with the analysis."""
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "thread_user_id": "pytest"},
        config=_config(),
    )
    brief = result["brief"]
    analysis = brief.analysis
    assert analysis is not None
    for insight in brief.insights:
        assert 0 <= insight.supporting_postings <= analysis.relevant_postings
    if brief.recommendations.salary_band_low is not None:
        assert analysis.salary.disclosed_postings >= 8


# --- jobs-API call budget ---------------------------------------------------


def test_direct_plan_execution_respects_the_call_ceiling() -> None:
    """A niche role that finds nothing still spent 27 calls across three
    attempts, because the deterministic fallback ignored the budget."""
    from app.config import settings
    from app.nodes.fetch import _execute_plan_directly
    from app.schemas import SearchPlan

    plan = SearchPlan(
        title_variants=[f"Variant {i}" for i in range(10)],
        location_query="Pune",
        country_code="in",
        target_postings=60,
        rationale="test",
    )
    state = {"search_plan": plan}

    _, calls, _ = _execute_plan_directly(state, already_spent=0)
    searches = [c for c in calls if c.startswith("search_job_postings")]
    assert len(searches) <= settings.max_tool_calls_per_run

    # Already near the ceiling: almost nothing further should be spent.
    _, calls, _ = _execute_plan_directly(
        state, already_spent=settings.max_tool_calls_per_run - 1
    )
    searches = [c for c in calls if c.startswith("search_job_postings")]
    assert len(searches) == 1
    assert any("ceiling reached" in c for c in calls)


def test_jobs_api_calls_are_counted_per_run_not_per_process() -> None:
    """make_samples runs three briefs in one process; sample 3 reported 20
    calls when it had made 12."""
    from app.tools import jobs_api

    before = jobs_api.call_count()
    jobs_api.fetch_postings(title="Data Analyst", location="Bangalore", limit=5)
    jobs_api.fetch_postings(title="Business Analyst", location="Bangalore", limit=5)
    mid = jobs_api.call_count()
    assert len(jobs_api.calls_since(before)) == 2

    jobs_api.fetch_postings(title="Analytics Analyst", location="Bangalore", limit=5)
    assert len(jobs_api.calls_since(mid)) == 1, "a later run must not inherit earlier calls"
    assert len(jobs_api.calls_since(before)) == 3


# --- the pause has to survive a restart -------------------------------------


def test_a_lost_thread_is_detected_rather_than_silently_restarted(tmp_path) -> None:
    """Resuming a thread the checkpointer has lost does NOT fail -- it quietly
    begins a fresh run with an empty request, which pauses again asking about
    nothing. The caller has to check first."""
    from app.graph import build_graph as build, thread_exists

    graph = build()
    live = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "t"}}
    graph.invoke({"raw_request": "Engineer, Texas", "thread_user_id": "t"}, config=live)
    assert thread_exists(graph, live)

    gone = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "t"}}
    assert not thread_exists(graph, gone)

    # Demonstrates why the check is needed: no exception, just a wrong run.
    result = graph.invoke(Command(resume={"anything": "x"}), config=gone)
    assert result.get("brief") is None


def test_sqlite_checkpointing_survives_a_new_process(tmp_path, monkeypatch) -> None:
    """A deployed app restarts between the question and the answer."""
    import importlib

    import app.config
    import app.graph

    monkeypatch.setenv("CHECKPOINT_DB", str(tmp_path / "cp.sqlite"))
    importlib.reload(app.config)
    importlib.reload(app.graph)
    try:
        cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "t"}}
        first = app.graph.build_graph()
        paused = first.invoke(
            {"raw_request": "Engineer, Texas", "thread_user_id": "t"}, config=cfg
        )
        assert "__interrupt__" in paused

        # A graph built fresh stands in for a restarted process.
        restarted = app.graph.build_graph()
        assert app.graph.thread_exists(restarted, cfg)
        done = restarted.invoke(
            Command(resume={"discipline": "software", "city_or_state": "Austin"}),
            config=cfg,
        )
        assert done["brief"].role == "Software Engineer"
        assert done["brief"].location == "Austin"
    finally:
        monkeypatch.delenv("CHECKPOINT_DB", raising=False)
        importlib.reload(app.config)
        importlib.reload(app.graph)

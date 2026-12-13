"""Step 3a -- plan the search, and widen it when the first attempt is thin."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from app.config import settings
from app.credentials import from_config
from app.llm import StructuredOutputError, structured_call
from app.schemas import SearchPlan
from app.state import ScoutState

_PLAN_SYSTEM = """You plan a job-board search for a recruitment analytics agent.

Produce 2-4 title variants for this role.

A variant is a DIFFERENT NAME FOR THE SAME JOB, not a related job. Apply this
test to each one: would a person doing this job be doing substantially the same
work day to day? If not, leave it out.

  Same job, different name:  "Data Analyst" / "Analytics Analyst"
  A related but different job: "Data Scientist", "Data Engineer",
                               "Business Analyst", "Data Governance Analyst"

Adjacent titles cost more than they add. Everything they return is filtered out
downstream as off-role, so a loose variant spends an API call and widens nothing.
Two precise variants beat four loose ones.

Rules:
- One job title per variant. No boolean operators, no commas, no "OR".
- Do not add seniority words unless the user asked for a seniority.
- exclusions should name words that would signal a posting is for a different
  profession with a similar title.
- Keep days_old at 30 unless the role is clearly niche.
"""


def plan_search(state: ScoutState, config: RunnableConfig) -> dict:
    """Draft the search plan from the (possibly clarified) hiring request."""
    request = state["hiring_request"]
    assert request is not None

    try:
        plan = structured_call(
            SearchPlan,
            _PLAN_SYSTEM,
            (
                f"Role: {request.role}\n"
                f"Location: {request.location}\n"
                f"Country code: {request.country_code}\n"
                f"Seniority: {request.seniority}\n"
                f"Work mode: {request.work_mode}\n"
                f"Other details: {', '.join(request.extra_details) or 'none'}\n"
                f"Target postings: {max(settings.min_postings * 2, 60)}"
            ),
            creds=from_config(config),
        )
    except StructuredOutputError as exc:
        # A single-variant plan is a worse plan, not a dead run.
        plan = SearchPlan(
            title_variants=[request.role],
            location_query=request.location,
            country_code=request.country_code,
            days_old=settings.default_days_old,
            target_postings=max(settings.min_postings * 2, 60),
            rationale="Fallback plan: the planner was unavailable, so only the literal role is searched.",
        )
        return {
            "search_plan": plan,
            "errors": [f"Search planning failed, using literal role: {exc}"],
            "run_log": ["plan: planner unavailable, fell back to literal role"],
        }

    # Keep the plan consistent with the request even if the model drifted.
    plan = plan.model_copy(
        update={
            "country_code": request.country_code,
            "location_query": plan.location_query or request.location,
        }
    )
    return {
        "search_plan": plan,
        "run_log": [f"plan: {len(plan.title_variants)} variant(s) -> {plan.title_variants}"],
    }


def broaden_search(state: ScoutState) -> dict:
    """Loosen the plan after a thin fetch. Called at most ``max_broaden_retries`` times.

    Widening is deliberately staged rather than all at once, so the brief can
    say precisely how far we had to reach. Attempt 1 widens the date window;
    attempt 2 also strips seniority qualifiers and drops to the base role,
    which trades precision for coverage.
    """
    plan = state["search_plan"]
    request = state["hiring_request"]
    assert plan is not None and request is not None
    attempt = state.get("fetch_attempts", 1)

    changes: list[str] = []
    updates: dict = {}

    new_days = min(plan.days_old * 3, 90)
    if new_days > plan.days_old:
        updates["days_old"] = new_days
        changes.append(f"date window widened from {plan.days_old} to {new_days} days")

    if attempt >= 2:
        # Strip qualifiers: "Senior Data Analyst" -> "Data Analyst", and add the
        # bare role as a catch-all variant.
        stripped = []
        for variant in plan.title_variants:
            words = [w for w in variant.split() if w.lower() not in {"senior", "junior", "lead", "principal", "associate"}]
            stripped.append(" ".join(words) or variant)
        base = request.role.strip()
        variants = list(dict.fromkeys([*stripped, base]))
        updates["title_variants"] = variants
        changes.append("seniority qualifiers dropped and the base role title added")

        if request.location.strip().lower() != plan.location_query.strip().lower():
            updates["location_query"] = request.location
            changes.append(f"location broadened to {request.location!r}")

    if not changes:
        changes.append("no further widening was possible; continuing with what we have")

    new_plan = plan.model_copy(update=updates) if updates else plan
    return {
        "search_plan": new_plan,
        "broaden_history": changes,
        "run_log": [f"broaden (attempt {attempt}): " + "; ".join(changes)],
    }

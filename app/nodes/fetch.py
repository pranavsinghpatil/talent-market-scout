"""Step 3b -- gather postings via model-driven tool calling.

The model is bound to ``search_job_postings`` and is given the plan plus
whatever it has already found. It decides how many calls to make and with what
arguments; the node executes those calls, feeds the results back as
``ToolMessage``s, and lets the model decide whether to search again.

Two implementation notes:

* **The node executes the tool calls rather than a prebuilt ToolNode.** The tool
  returns only a compact preview to the model, while the node keeps the full
  posting bodies in graph state. Posting descriptions are long; pushing 200 of
  them through the model's context twice (once to fetch, once to analyse) would
  be slow, expensive and pointless.
* **There is a deterministic fallback.** If the model makes no tool calls -- or
  the LLM is unavailable entirely -- the node executes the plan directly. The
  agent is allowed to be smart, but it is not allowed to be the single point of
  failure for "did we get any data at all".
"""

from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from app.credentials import from_config

from app.config import settings
from app.llm import get_model, using_stub
from app.schemas import Posting
from app.state import ScoutState
from app.tools.jobs_api import JOBS_TOOLS, fetch_postings

log = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3

# Adzuna reports annual pay in the local currency without naming it.
_COUNTRY_CURRENCY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "es": "EUR", "it": "EUR", "at": "EUR", "sg": "SGD",
    "za": "ZAR", "nz": "NZD", "pl": "PLN", "br": "BRL", "mx": "MXN",
}

_FETCH_SYSTEM = """You gather job postings using the search_job_postings tool.

You are given a search plan. Make one tool call per title variant, in parallel
where you can. Use the plan's location, country_code and days_old.

After seeing the results:
- If you have reached the target number of postings, stop calling tools and
  reply with a one-line summary.
- If a specific variant returned zero postings or an error, you may try one
  reworded title for it. Do not repeat an identical call.
- Do not invent title variants unrelated to the role.

Never call the tool more than 6 times in total.
"""


def _stamp_currency(postings: list[Posting], country_code: str) -> list[Posting]:
    """Fill in the currency Adzuna omits, from the country we searched."""
    currency = _COUNTRY_CURRENCY.get(country_code)
    if not currency:
        return postings
    out = []
    for p in postings:
        if p.salary_currency is None and (p.salary_min or p.salary_max):
            p = p.model_copy(update={"salary_currency": currency})
        out.append(p)
    return out


def _execute_plan_directly(
    state: ScoutState, already_spent: int = 0, creds=None
) -> tuple[list[Posting], list[str], list[str]]:
    """Deterministic fallback: one search per title variant in the plan.

    Honours the same per-run call ceiling as the model-driven path. Without it
    a niche role that finds nothing still spends a call per variant per retry.
    """
    plan = state["search_plan"]
    assert plan is not None
    per_variant = max(10, plan.target_postings // max(len(plan.title_variants), 1))
    collected: list[Posting] = []
    calls: list[str] = []
    errors: list[str] = []
    for variant in plan.title_variants:
        if already_spent + len(calls) >= settings.max_tool_calls_per_run:
            calls.append("(jobs-API call ceiling reached for this run)")
            break
        postings, error = fetch_postings(
            title=variant,
            location=plan.location_query,
            country_code=plan.country_code,
            days_old=plan.days_old,
            limit=min(per_variant, 50),
            creds=creds,
        )
        calls.append(f"search_job_postings(title={variant!r}) -> {len(postings)}")
        if error:
            errors.append(f"{variant}: {error}")
        collected.extend(postings)
    return collected, calls, errors


def gather_postings(state: ScoutState, config: RunnableConfig) -> dict:
    """Let the model drive the jobs API, then write postings into state."""
    plan = state["search_plan"]
    assert plan is not None
    attempt = state.get("fetch_attempts", 0) + 1
    already = len(state.get("postings") or [])
    creds = from_config(config)

    collected: list[Posting] = []
    calls: list[str] = []
    errors: list[str] = []
    ceiling_hit = False

    if using_stub(creds):
        # The offline test double cannot do tool calling; exercise the plan path.
        collected, calls, errors = _execute_plan_directly(state, 0, creds)
        calls.append("(offline stub model: plan executed directly, no model-driven tool calls)")
        return {
            "postings": _stamp_currency(collected, plan.country_code),
            "fetch_attempts": attempt,
            "tool_calls_made": calls,
            "errors": errors,
            "run_log": [f"fetch (attempt {attempt}): stub mode, {len(collected)} postings"],
        }

    try:
        model = get_model(creds=creds).bind_tools(JOBS_TOOLS)
        messages: list = [
            SystemMessage(content=_FETCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Search plan:\n{plan.describe()}\n"
                    f"Exclusions: {', '.join(plan.exclusions) or 'none'}\n"
                    f"Postings already gathered in earlier attempts: {already}\n"
                    f"Attempt {attempt} of {settings.max_broaden_retries + 1}."
                )
            ),
        ]

        for _round in range(MAX_TOOL_ROUNDS):
            response: AIMessage = model.invoke(messages)
            messages.append(response)
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                break

            # Every tool call must get a ToolMessage back, including the ones
            # we decline to run. A provider that sees an assistant turn with an
            # unanswered call rejects the next request outright.
            for call in tool_calls:
                spent = len(state.get("tool_calls_made") or []) + len(calls)
                if spent >= settings.max_tool_calls_per_run:
                    ceiling_hit = True
                    messages.append(
                        ToolMessage(
                            tool_call_id=call.get("id", ""),
                            content="skipped: this run has reached its jobs-API call limit",
                        )
                    )
                    continue
                args = dict(call.get("args") or {})
                title = str(args.get("title") or plan.title_variants[0])
                postings, error = fetch_postings(
                    title=title,
                    location=str(args.get("location") or plan.location_query),
                    country_code=str(args.get("country_code") or plan.country_code),
                    days_old=int(args.get("days_old") or plan.days_old),
                    limit=min(int(args.get("limit") or 50), 50),
                    creds=creds,
                )
                collected.extend(postings)
                calls.append(f"search_job_postings(title={title!r}) -> {len(postings)}")
                if error:
                    errors.append(f"{title}: {error}")
                messages.append(
                    ToolMessage(
                        tool_call_id=call.get("id", ""),
                        content=(
                            f"count={len(postings)} error={error or 'null'} "
                            f"running_total={already + len(collected)} "
                            f"target={plan.target_postings}"
                        ),
                    )
                )

            if ceiling_hit:
                calls.append("(jobs-API call ceiling reached for this run)")
                break
            if already + len(collected) >= plan.target_postings:
                break

    except Exception as exc:  # noqa: BLE001
        log.warning("Model-driven fetch failed (%s); executing the plan directly", exc)
        errors.append(f"Model-driven fetch failed, executed plan directly: {exc}")

    # Safety net: if the model contributed nothing usable, run the plan ourselves.
    if not collected:
        spent = len(state.get("tool_calls_made") or []) + len(calls)
        direct, direct_calls, direct_errors = _execute_plan_directly(state, spent, creds)
        collected.extend(direct)
        calls.extend(direct_calls)
        errors.extend(direct_errors)

    collected = _stamp_currency(collected, plan.country_code)

    # Cap before analysis. The reducer de-duplicates on merge, so this cap is a
    # cost guard, not a correctness guard.
    if len(collected) > settings.max_postings:
        calls.append(f"capped at MAX_POSTINGS={settings.max_postings}")
        collected = collected[: settings.max_postings]

    return {
        "postings": collected,
        "fetch_attempts": attempt,
        "tool_calls_made": calls,
        "errors": errors,
        "run_log": [
            f"fetch (attempt {attempt}): {len(calls)} tool call(s), "
            f"{len(collected)} postings returned"
        ],
    }

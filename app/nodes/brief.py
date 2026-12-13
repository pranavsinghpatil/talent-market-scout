"""Step 5 -- assemble the market brief.

Division of labour, which is the point of this node:

* ``app/scoring.py`` produces the facts: counts, medians, confidence tiers and
  the outlook verdict.
* The LLM is handed those facts and asked only to *phrase* them -- summary
  wording, insight sentences, the suggested title, the ordering of lead skills,
  and the one-line outlook reason.
* This node then re-attaches the confidence tags and support counts from
  scoring, overriding anything the model might have said about them.

So the model cannot invent a statistic, cannot upgrade a Low-confidence finding
to High, and cannot change the outlook verdict. The worst it can do is phrase a
true fact awkwardly.
"""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableConfig

from app.credentials import from_config
from app.llm import StructuredOutputError, structured_call
from app.memory import remember
from app.schemas import (
    BriefNarrative,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from app.scoring import (
    build_insights,
    hiring_outlook,
    outlook_caveats,
    outlook_with_reason,
    recommended_band,
)
from app.state import ScoutState

_BRIEF_SYSTEM = """You write a short talent-market brief for a customer success manager
who will hand it to a paying client.

You are given findings that have already been computed. Your job is wording only.

Hard rules:
- Copy every figure exactly as it is written in the finding you are rewording,
  including thousands separators and currency codes. Never compute, re-round,
  re-format, estimate or extrapolate a figure, and never introduce one.
- Return one entry per finding id. Do not merge two findings, drop one, reorder
  the meaning, or invent an id.
- If the data says pay was not disclosed, say that plainly. Do not suggest a band.
- No filler: avoid "in today's competitive landscape", "robust", "dynamic market".
- Summary is 2-3 sentences. Each insight statement is one sentence under 30 words.
- Write in British English. Be specific and slightly blunt.
"""


_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def _keeps_every_figure(computed: str, reworded: str) -> bool:
    """Whether a reworded finding still carries the computed statement's numbers.

    The prompt tells the model to copy figures verbatim. This checks it, so the
    guarantee lives in code rather than in a sentence the model may ignore. A
    rewording that drops, re-rounds or re-renders a figure is discarded and the
    computed wording is used instead.
    """
    return set(_FIGURE.findall(computed)) <= set(_FIGURE.findall(reworded))


def _data_quality_warnings(state: ScoutState) -> list[str]:
    """Collect data-quality notes, de-duplicated.

    Per-batch notes repeat the same sentence N times, which buries the one-off
    warnings that actually need reading.
    """
    prefix = "data quality: "
    seen: list[str] = []
    for line in state.get("run_log") or []:
        if not line.startswith(prefix):
            continue
        note = line[len(prefix) :]
        if note not in seen:
            seen.append(note)
    return seen


def write_brief(state: ScoutState, config: RunnableConfig) -> dict:
    """Build the MarketBrief from deterministic analysis plus LLM wording."""
    request = state["hiring_request"]
    analysis = state.get("analysis")
    assert request is not None

    if analysis is None:
        # Should not happen, but a brief that explains the failure beats a crash.
        return {
            "brief": MarketBrief(
                role=request.role,
                location=request.location,
                summary=(
                    "No market brief could be produced: no postings were analysed. "
                    "The jobs API returned nothing usable for this role and location."
                ),
                insights=[],
                recommendations=Recommendations(suggested_job_title=request.role),
                hiring_outlook=HiringOutlook(
                    verdict="Hard to fill",
                    reason="No postings were found, which is itself a signal of a very thin market.",
                ),
                run_notes=_run_notes(state, 0, 0),
            ),
            "run_log": ["brief: produced an empty-market brief"],
        }

    facts = build_insights(analysis)
    state_errors: list[str] = []
    top_skills_line = ", ".join(sk.skill for sk in analysis.top_skills[:6]) or "none"
    band_low, band_high, band_currency = recommended_band(analysis)
    outlook_verdict, outlook_signals = hiring_outlook(analysis)

    factual_statements = "\n".join(
        f"- id={f['id']} | {f['statement']}" for f in facts
    )

    narrative: BriefNarrative | None = None
    try:
        narrative = structured_call(
            BriefNarrative,
            _BRIEF_SYSTEM,
            (
                f"Role: {request.role}\n"
                f"Location: {request.location}\n"
                f"Hiring outlook verdict (already decided, do not change it): {outlook_verdict}\n"
                f"Signals behind that verdict: {'; '.join(outlook_signals) or 'none'}\n"
                f"Caveats to report but NOT to treat as reasons for the verdict: "
                f"{'; '.join(outlook_caveats(analysis)) or 'none'}\n"
                f"Recommended salary band from data: "
                f"{band_currency or ''} {band_low}-{band_high}\n"
                f"Top skills in the data, most frequent first: {top_skills_line}\n\n"
                f"Findings to reword. Return one entry per id, keeping the id, and copy "
                f"every figure exactly as written here:\n"
                f"{factual_statements}"
            ),
            creds=from_config(config),
        )
    except StructuredOutputError:
        # Wording is a nice-to-have; the facts are not. Fall back to template
        # sentences built from the same analysis data.
        narrative = None

    # --- insights: model wording, scoring's confidence and support ----------
    # Matched by id. A sentence the model did not return, or returned under an
    # id we never issued, falls back to the computed wording rather than being
    # attached to the wrong numbers.
    reworded = {r.id: r.statement for r in (narrative.insights if narrative else [])}
    insights: list[Insight] = []
    rejected: list[str] = []
    for fact in facts:
        candidate = reworded.get(fact["id"])
        if candidate and not _keeps_every_figure(fact["statement"], candidate):
            rejected.append(fact["id"])
            candidate = None
        insights.append(
            Insight(
                statement=candidate or fact["statement"],
                confidence=fact["confidence"],
                supporting_postings=fact["supporting_postings"],
                basis=fact["basis"],
            )
        )
    if rejected:
        state_errors.append(
            f"Reworded insight(s) {', '.join(rejected)} changed or dropped a figure and "
            f"were replaced with the computed wording."
        )
    unmatched = set(reworded) - {f["id"] for f in facts}
    if unmatched:
        state_errors.append(
            f"Model returned insight id(s) that were never issued and were discarded: "
            f"{', '.join(sorted(unmatched))}"
        )

    # --- recommendations ----------------------------------------------------
    data_lead_skills = [s.skill for s in analysis.top_skills[:6]]
    lead_skills = (narrative.lead_skills if narrative else None) or data_lead_skills
    # Only keep skills that genuinely appear in the data.
    allowed = {s.skill.lower() for s in analysis.top_skills}
    lead_skills = [s for s in lead_skills if s.lower() in allowed] or data_lead_skills

    rec_notes = list(narrative.recommendation_notes) if narrative else []
    if band_low is None:
        rec_notes.insert(
            0,
            f"No salary band is recommended: only {analysis.salary.disclosed_postings} of "
            f"{analysis.relevant_postings} relevant postings disclosed pay, which is too thin to quote.",
        )

    recommendations = Recommendations(
        suggested_job_title=(narrative.suggested_job_title if narrative else None)
        or (analysis.top_skills and request.role)
        or request.role,
        salary_band_low=band_low,
        salary_band_high=band_high,
        salary_currency=band_currency,
        lead_skills=lead_skills[:6],
        notes=rec_notes,
    )

    outlook = outlook_with_reason(analysis, narrative.outlook_reason if narrative else None)

    summary = (
        narrative.summary
        if narrative
        else (
            f"{analysis.relevant_postings} relevant {request.role} postings are live in "
            f"{request.location}. "
            + (
                f"Median advertised pay is {analysis.salary.currency or ''} "
                f"{analysis.salary.median:,.0f} per year. "
                if analysis.salary.median
                else "Pay is largely undisclosed. "
            )
            + f"Outlook: {outlook.verdict.lower()}."
        )
    )

    brief = MarketBrief(
        role=request.role,
        location=request.location,
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        run_notes=_run_notes(
            state,
            analysis.total_fetched,
            analysis.total_analysed,
            analysis.excluded_examples,
        ),
        analysis=analysis,
    )

    # Remember the currency we ended up reporting in (stretch goal).
    remember(
        state.get("thread_user_id") or "default",
        {
            "currencies": (
                {request.country_code: analysis.salary.currency}
                if analysis.salary.currency
                else None
            ),
            "country_code": request.country_code,
        },
    )

    return {
        "brief": brief,
        "run_log": [
            f"brief: {len(insights)} insight(s), outlook={outlook.verdict}"
            + ("" if narrative else " (narrative fell back to template wording)")
        ],
        "errors": state_errors
        + ([] if narrative else ["Brief narrative generation failed; used template wording."]),
    }


def _run_notes(
    state: ScoutState, fetched: int, analysed: int, excluded: list[str] | None = None
) -> RunNotes:
    questions = [q.question for q in (state.get("clarifying_questions") or [])]
    answers_map = state.get("clarification_answers") or {}
    answers = [f"{k}: {v}" for k, v in answers_map.items()]
    return RunNotes(
        questions_asked=questions,
        answers_given=answers,
        postings_fetched=fetched,
        postings_analysed=analysed,
        fetch_attempts=state.get("fetch_attempts", 0),
        broadened=list(state.get("broaden_history") or []),
        assumptions=list(dict.fromkeys(state.get("assumptions") or [])),
        data_quality_warnings=_data_quality_warnings(state),
        excluded_examples=list(excluded or []),
        errors=list(dict.fromkeys(state.get("errors") or [])),
    )

"""Step 4 -- batched analysis, fanned out with the Send API.

How the >200-postings requirement is met:

``fan_out_batches`` is a conditional edge that slices ``state["postings"]`` into
chunks of ``BATCH_SIZE`` and returns one ``Send("analyse_batch", ...)`` per
chunk. LangGraph runs those nodes in parallel, each with its own small state,
and every one of them writes to ``batch_findings``, which has an ``operator.add``
reducer -- so the fan-in is handled by the state schema rather than by glue code.

Each batch only ever sees ~40 truncated postings, so context length is a
function of BATCH_SIZE, not of how many postings the market happens to have.

A batch that fails does not fail the run: its exception is captured as a note,
and ``merge_findings`` reports exactly how many postings were lost.
"""

from __future__ import annotations

import logging

from langgraph.types import Send

from app.config import settings
from app.llm import StructuredOutputError, structured_call
from app.scoring import merge_batches
from app.schemas import BatchFindings, Posting
from app.state import BatchState, ScoutState

log = logging.getLogger(__name__)

# Descriptions are long and repetitive; the first ~1200 characters carry the
# requirements in almost every posting format.
DESCRIPTION_CHARS = 1200

_ANALYSIS_SYSTEM = """You extract structured facts from job postings. You are a reader, not an analyst.

For each posting, return one PostingFacts object. Rules:

1. is_relevant: true if the posting is for the requested role OR for one of the
   accepted equivalent titles you are given. Those equivalents were chosen
   deliberately, so do not reject a posting merely for carrying one of them.
   Reject a posting only when the actual job is a different profession:
   a "Data Entry Operator" is NOT a "Data Analyst"; a "Sales Engineer" is NOT a
   "Software Engineer". Judge the work described, not the job title wording.
   A false positive corrupts every number downstream, but so does rejecting
   two thirds of a market.
2. skills: name only skills and tools that appear in the posting's title or text.
   Short noun phrases, maximum 12. Do not infer skills that are merely typical of
   the role. Many descriptions are truncated snippets; extract what is there and
   leave the list short rather than padding it from what the role usually needs.
3. salary_is_stated: true ONLY when the posting gives a real figure. "Competitive
   salary", "salary as per industry standards" and "negotiable" are NOT figures.
4. salary_period: read it from the text -- "per hour", "/hr", "per month", "LPA"
   (= per year), "p.a." (= per year). If a figure has no period, use "unknown";
   do not guess.
5. Return exactly one object per posting given, with posting_id echoed verbatim.

Do not count anything. Do not compute averages. Do not summarise the market.
"""


# Adzuna's search endpoint returns a snippet, not the full advert: typically a
# couple of hundred characters ending in an ellipsis. Anything at or under this
# length is treated as truncated for reporting purposes.
TRUNCATED_DESCRIPTION_CHARS = 260


def _looks_truncated(posting: Posting) -> bool:
    text = (posting.description or "").rstrip()
    return len(text) <= TRUNCATED_DESCRIPTION_CHARS or text.endswith(("\u2026", "..."))


def _render_posting(posting: Posting) -> str:
    salary_hint = ""
    if posting.salary_min or posting.salary_max:
        salary_hint = (
            f"\nAPI salary fields: min={posting.salary_min} max={posting.salary_max} "
            f"currency={posting.salary_currency or 'unknown'} "
            f"predicted={posting.salary_is_predicted}"
        )
    description = posting.description[:DESCRIPTION_CHARS]
    return (
        f"--- posting_id: {posting.id}\n"
        f"Title: {posting.title}\n"
        f"Company: {posting.company}\n"
        f"Location: {posting.location}\n"
        f"Posted: {posting.created or 'unknown'}"
        f"{salary_hint}\n"
        f"Description: {description}"
    )


def fan_out_batches(state: ScoutState) -> list[Send] | str:
    """Conditional edge: one parallel ``analyse_batch`` per chunk of postings."""
    postings = state.get("postings") or []
    if not postings:
        # Nothing to analyse. Skip the fan-out; merge_findings reports the gap
        # and write_brief produces an honest empty-market brief.
        return "merge_findings"

    request = state.get("hiring_request")
    if request is None:
        return "merge_findings"
    plan = state.get("search_plan")

    size = max(settings.batch_size, 1)
    chunks = [postings[i : i + size] for i in range(0, len(postings), size)]
    total = len(chunks)
    return [
        Send(
            "analyse_batch",
            BatchState(
                batch_index=i,
                batch_total=total,
                postings=chunk,
                role=request.role,
                location=request.location,
                title_variants=list(plan.title_variants) if plan else [request.role],
            ),
        )
        for i, chunk in enumerate(chunks)
    ]


def analyse_batch(state: BatchState) -> dict:
    """Extract facts from one batch. Runs in parallel with its siblings."""
    postings = state["postings"]
    index = state["batch_index"]
    total = state["batch_total"]

    variants = [v for v in (state.get("title_variants") or []) if v]
    accepted = ", ".join(variants) if variants else state["role"]
    user_prompt = (
        f"Requested role: {state['role']}\n"
        f"Accepted equivalent titles: {accepted}\n"
        f"Requested location: {state['location']}\n"
        f"Batch {index + 1} of {total}; {len(postings)} postings.\n\n"
        + "\n\n".join(_render_posting(p) for p in postings)
    )

    try:
        findings = structured_call(BatchFindings, _ANALYSIS_SYSTEM, user_prompt)
    except StructuredOutputError as exc:
        log.warning("batch %s/%s failed: %s", index + 1, total, exc)
        return {
            "batch_findings": [
                BatchFindings(
                    facts=[],
                    notes=[
                        f"Batch {index + 1}/{total} ({len(postings)} postings) could not be "
                        f"analysed and was skipped."
                    ],
                )
            ],
            "errors": [f"Batch {index + 1}/{total} failed: {exc}"],
            "run_log": [f"analyse: batch {index + 1}/{total} FAILED"],
        }

    # Discard hallucinated ids so a confused batch cannot inject phantom postings.
    valid_ids = {p.id for p in postings}
    kept = [f for f in findings.facts if f.posting_id in valid_ids]
    dropped = len(findings.facts) - len(kept)
    notes = list(findings.notes)
    truncated = sum(1 for p in postings if _looks_truncated(p))
    if truncated:
        notes.append(
            f"Batch {index + 1}/{total}: {truncated} of {len(postings)} postings had a "
            f"truncated description from the jobs API, so their skill lists are "
            f"incomplete and skill frequencies understate the real market."
        )
    if dropped:
        notes.append(f"Batch {index + 1}/{total}: dropped {dropped} fact(s) with unrecognised posting ids.")
    missing = len(valid_ids) - len(kept)
    if missing > 0:
        notes.append(f"Batch {index + 1}/{total}: {missing} posting(s) were not returned by the model.")

    return {
        "batch_findings": [BatchFindings(facts=kept, notes=notes)],
        "run_log": [
            f"analyse: batch {index + 1}/{total} -> {len(kept)} facts "
            f"({sum(1 for f in kept if f.is_relevant)} relevant)"
        ],
    }


def merge_findings(state: ScoutState) -> dict:
    """Fold every batch into one deterministic analysis."""
    batches = state.get("batch_findings") or []
    postings = state.get("postings") or []
    analysis, warnings = merge_batches(batches, postings)
    return {
        "analysis": analysis,
        "assumptions": analysis.salary.normalisation_notes,
        "run_log": [
            f"merge: {analysis.total_analysed} analysed, {analysis.relevant_postings} relevant, "
            f"{analysis.irrelevant_postings} rejected, "
            f"{len(analysis.top_skills)} distinct skills, "
            f"{analysis.salary.disclosed_postings} with pay",
            *[f"data quality: {w}" for w in warnings],
        ],
    }

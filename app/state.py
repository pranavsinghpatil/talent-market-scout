"""The graph state.

This is the first thing the interviewer will ask about, so every field is
documented and grouped by the phase that writes it.

Three fields use reducers rather than last-write-wins:

* ``postings``       -- merged with de-duplication, because the fetch node can
                        run up to three times (initial + 2 broaden retries) and
                        each run must add to, not replace, what we already have.
* ``batch_findings`` -- appended, because the Send API fans out N parallel
                        analysis nodes that all write to this one key.
* ``run_log`` / ``assumptions`` / ``errors`` -- appended, so the audit trail
                        survives every node and ends up in the brief's run notes.

Everything else is plain last-write-wins, which is what you want for a value a
single node owns.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from app.schemas import (
    AmbiguityVerdict,
    BatchFindings,
    ClarifyingQuestion,
    HiringRequest,
    MarketBrief,
    MergedAnalysis,
    Posting,
    SearchPlan,
)


def merge_postings(left: list[Posting], right: list[Posting]) -> list[Posting]:
    """Reducer: concatenate two posting lists, dropping duplicates.

    De-duplication lives in the reducer rather than in the fetch node on
    purpose -- it means the invariant "state.postings contains no duplicates"
    holds no matter how many times or from how many places postings are added.
    """
    seen: set[str] = set()
    merged: list[Posting] = []
    for posting in [*(left or []), *(right or [])]:
        key = posting.dedupe_key()
        if key in seen:
            continue
        seen.add(key)
        merged.append(posting)
    return merged


class ScoutState(TypedDict, total=False):
    """State for the Talent Market Scout graph."""

    # --- phase 1: intake -------------------------------------------------
    raw_request: str
    """Whatever the user originally typed, kept verbatim for the audit trail."""

    thread_user_id: str
    """Identifies the user for the long-term preference Store (stretch goal)."""

    hiring_request: HiringRequest | None
    """Structured version of raw_request. Written by `intake`."""

    user_prefs: dict
    """Preferences recalled from the LangGraph Store, e.g. {"currency": "INR"}."""

    # --- phase 2: human-in-the-loop clarification ------------------------
    ambiguity: AmbiguityVerdict | None
    """Why (or whether) we decided to pause. Drives the `needs_clarification` edge."""

    clarifying_questions: list[ClarifyingQuestion]
    """The 1-3 questions shown to the user during the interrupt."""

    clarification_answers: dict[str, str]
    """question id -> the user's answer, merged back into hiring_request."""

    clarification_rounds: int
    """Guards against an infinite ask-loop when the user answers vaguely."""

    # --- phase 3: planning ------------------------------------------------
    search_plan: SearchPlan | None
    """How we will query the jobs API. Written by `plan_search`, mutated by `broaden_search`."""

    plan_approved: bool
    """Set by the optional second pause. True when approval is disabled."""

    # --- phase 4: fetching ------------------------------------------------
    postings: Annotated[list[Posting], merge_postings]
    """All unique postings gathered so far."""

    fetch_attempts: int
    """1 after the first fetch; increments on each broaden retry."""

    broaden_history: Annotated[list[str], operator.add]
    """Human-readable record of what we loosened and why."""

    tool_calls_made: Annotated[list[str], operator.add]
    """Each jobs-API call the model chose to make, for the demo and the run notes."""

    # --- phase 5: analysis -------------------------------------------------
    batch_findings: Annotated[list[BatchFindings], operator.add]
    """Fan-in target for the parallel batch-analysis nodes."""

    analysis: MergedAnalysis | None
    """Deterministic merge of every batch. The single source of truth for numbers."""

    # --- phase 6: output ---------------------------------------------------
    brief: MarketBrief | None
    brief_markdown: str

    # --- cross-cutting audit trail ------------------------------------------
    run_log: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]


class BatchState(TypedDict):
    """Input schema for one fanned-out analysis node (via the Send API).

    A separate schema keeps the batch node honest: it can only see its own
    slice of postings plus the context it needs, never the whole state.
    """

    batch_index: int
    batch_total: int
    postings: list[Posting]
    role: str
    location: str
    title_variants: list[str]
    """The titles the plan deliberately searched for.

    Without this the analyser rejects postings the planner went looking for:
    a run that searches "Business Analyst" as a variant of "Data Analyst" and
    then discards every Business Analyst posting has thrown away its own work.
    """

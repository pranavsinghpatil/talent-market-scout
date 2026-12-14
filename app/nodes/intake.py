"""Step 1 -- intake, plus the ambiguity decision that drives the first pause.

Two nodes live here:

``intake_request``
    Free text -> typed ``HiringRequest``, with remembered preferences applied.

``assess_ambiguity``
    Decides whether we need to pause. This is a *node* rather than logic inside
    the conditional edge on purpose: the edge function then just reads a value
    from state, which keeps routing cheap, deterministic and inspectable in the
    LangGraph trace. An edge that quietly calls an LLM is a bad time.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from app.config import settings
from app.credentials import from_config
from app.llm import StructuredOutputError, structured_call
from app.memory import describe, recall
from app.schemas import AmbiguityVerdict, ClarifyingQuestion, HiringRequest
from app.state import ScoutState

# Bare role nouns that mean several unrelated professions on their own.
# Used as a cheap deterministic guard so the pause still happens when the LLM is
# feeling agreeable, and so the graph behaves sensibly if the model is down.
#
# The rule is "the role is *nothing but* one of these words", not "contains one":
# "Engineer" is ambiguous, "Data Analyst" is not.
_AMBIGUOUS_ROLE_TERMS = {
    "engineer", "engineering", "developer", "analyst", "consultant", "manager",
    "designer", "specialist", "coordinator", "technician", "scientist", "architect",
    "officer", "executive", "associate", "lead", "intern",
}

# Words that qualify a role without disambiguating the profession.
_QUALIFIER_WORDS = {
    "senior", "junior", "mid", "midlevel", "principal", "staff", "chief", "head",
    "of", "the", "a", "an", "and", "ii", "iii", "i", "level", "sr", "jr",
}

# Locations big enough that "the whole thing" is a different search from "one city".
_BROAD_LOCATION_TERMS = {
    # countries and multi-country regions
    "india", "usa", "us", "united states", "uk", "united kingdom", "canada",
    "australia", "germany", "france", "europe", "apac", "emea", "north america",
    # US states
    "texas", "california", "florida", "new york state", "washington state",
    "illinois", "georgia", "massachusetts", "colorado", "arizona", "ohio",
    # Indian states and union territories with more than one hiring hub
    "maharashtra", "karnataka", "telangana", "tamil nadu", "gujarat", "haryana",
    "uttar pradesh", "west bengal", "kerala", "andhra pradesh", "punjab",
    "rajasthan", "madhya pradesh", "delhi ncr", "ncr",
    # other
    "ontario", "british columbia", "bavaria", "scotland", "wales",
}

_INTAKE_SYSTEM = """You normalise hiring requests for a recruitment analytics agent.

Extract exactly what the user said. Do not invent a seniority, a work mode or a
currency that is not in their words -- leave those as 'unknown' or null.
Infer only the two-letter country code, from the location.
"""

_AMBIGUITY_SYSTEM = """You decide whether a hiring request can be searched as-is.

Mark it ambiguous ONLY when an answer would change which job postings we search for:
- the role maps to several unrelated professions (e.g. "Engineer" -> software, civil, mechanical)
- the location could mean a whole state/country or a single city, and that changes the market
- the role is so generic that postings would be a meaningless blend

Do NOT mark it ambiguous for missing nice-to-haves such as seniority, salary
expectations or contract type. We can analyse the market without those and say so.

If ambiguous, ask between 1 and 3 questions. Each question must be answerable in
a few words and must offer 2-4 concrete example answers.
If not ambiguous, return is_ambiguous=false with empty reasons and questions.
"""


def intake_request(state: ScoutState, config: RunnableConfig) -> dict:
    """Parse the raw request and apply remembered preferences."""
    raw = (state.get("raw_request") or "").strip()
    user_id = state.get("thread_user_id") or "default"
    prefs = recall(user_id)

    try:
        request = structured_call(
            HiringRequest,
            _INTAKE_SYSTEM,
            f"Hiring request:\n{raw}",
            creds=from_config(config),
        )
    except StructuredOutputError as exc:
        # Degrade rather than die: treat the whole string as the role so the
        # clarifying pause can rescue the run.
        return {
            "hiring_request": HiringRequest(role=raw or "unspecified role", location="unspecified"),
            "user_prefs": prefs,
            "errors": [f"Intake parsing failed, falling back to raw text: {exc}"],
            "run_log": ["intake: structured parse failed, using raw request"],
        }

    assumptions: list[str] = []
    # Remembered currency fills a gap, but only for the country it was learned
    # in -- otherwise a previous US run would quote an Indian market in USD --
    # and it never overrides what the user actually said.
    remembered_currency = (prefs.get("currencies") or {}).get(request.country_code)
    if not request.currency and remembered_currency:
        request = request.model_copy(update={"currency": remembered_currency})
        assumptions.append(
            f"Reporting in {remembered_currency}, remembered from a previous "
            f"{request.country_code.upper()} run."
        )

    return {
        "hiring_request": request,
        "user_prefs": prefs,
        "clarification_rounds": 0,
        "fetch_attempts": 0,
        "plan_approved": not settings.enable_plan_approval,
        "assumptions": assumptions,
        "run_log": [
            f"intake: role={request.role!r} location={request.location!r} "
            f"country={request.country_code!r}",
            f"memory: {describe(prefs)}",
        ],
    }


def _deterministic_flags(request: HiringRequest) -> list[str]:
    """Rule-based ambiguity signals, independent of the model."""
    flags: list[str] = []
    role_words = {w.strip(" ,.-").lower() for w in request.role.split()}
    role_words.discard("")
    # Strip qualifiers, then see whether anything *specific* is left.
    meaningful = role_words - _QUALIFIER_WORDS
    specific = meaningful - _AMBIGUOUS_ROLE_TERMS
    if meaningful and not specific:
        # e.g. "Engineer", "Senior Engineer", "Lead Developer" -> no discipline given.
        flags.append(f"'{request.role}' names no discipline and covers several unrelated professions")
    if request.location.strip().lower() in _BROAD_LOCATION_TERMS:
        flags.append(f"'{request.location}' could mean the whole region or one city")
    if not request.location.strip() or request.location.strip().lower() == "unspecified":
        flags.append("no location was given")
    return flags


def assess_ambiguity(state: ScoutState, config: RunnableConfig) -> dict:
    """Decide whether to pause, and prepare the questions if so."""
    request = state["hiring_request"]
    assert request is not None
    rounds = state.get("clarification_rounds", 0)

    # One pause only. A second round of questions on a vague answer annoys the
    # user more than an assumption does -- we assume and disclose instead.
    if rounds >= settings.max_clarification_rounds:
        return {
            "ambiguity": AmbiguityVerdict(is_ambiguous=False, reasons=["clarification budget used"]),
            "run_log": ["ambiguity: budget used, continuing with what we have"],
        }

    flags = _deterministic_flags(request)
    try:
        verdict = structured_call(
            AmbiguityVerdict,
            _AMBIGUITY_SYSTEM,
            (
                f"Role: {request.role}\n"
                f"Location: {request.location} ({request.country_code})\n"
                f"Seniority: {request.seniority}\n"
                f"Work mode: {request.work_mode}\n"
                f"Other details: {', '.join(request.extra_details) or 'none'}\n\n"
                f"Rule-based signals already detected: {flags or 'none'}"
            ),
            creds=from_config(config),
        )
    except StructuredOutputError as exc:
        # Fall back to the rules alone, with a generic question per flag.
        verdict = AmbiguityVerdict(
            is_ambiguous=bool(flags),
            reasons=flags,
            questions=[
                ClarifyingQuestion(
                    id=f"flag_{i}",
                    question=f"Could you be more specific? {flag}.",
                    why="The search titles depend on this.",
                    suggested_answers=[],
                )
                for i, flag in enumerate(flags[:3])
            ],
        )
        return {
            "ambiguity": verdict,
            "clarifying_questions": verdict.questions,
            "errors": [f"Ambiguity check fell back to rules only: {exc}"],
            "run_log": ["ambiguity: LLM unavailable, used deterministic rules"],
        }

    # The rules win ties: if a rule fired and the model said "clear", we still
    # pause. False pauses cost the user ten seconds; a wrong market brief costs
    # them a client conversation.
    if flags and not verdict.is_ambiguous:
        verdict = verdict.model_copy(
            update={
                "is_ambiguous": True,
                "reasons": [*verdict.reasons, *flags],
                "questions": verdict.questions
                or [
                    ClarifyingQuestion(
                        id="scope",
                        question=f"Which specific {request.role.lower()} discipline and which city?",
                        why="It changes both the titles we search and the market we report.",
                        suggested_answers=[],
                    )
                ],
            }
        )

    questions = verdict.questions[:3] if verdict.is_ambiguous else []
    return {
        "ambiguity": verdict,
        "clarifying_questions": questions,
        "run_log": [
            "ambiguity: "
            + ("pausing - " + "; ".join(verdict.reasons) if verdict.is_ambiguous else "request is clear")
        ],
    }

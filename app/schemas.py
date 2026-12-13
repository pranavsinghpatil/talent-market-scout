"""Pydantic schemas.

Three families of model live here:

1. *Inputs the LLM produces*  -- HiringRequest, AmbiguityVerdict, SearchPlan,
   PostingFacts, BatchFindings.  These are what we hand to
   `model.with_structured_output(...)`, so their field descriptions double as
   prompt instructions.  Keep them tight and unambiguous.

2. *Deterministic analysis output* -- MergedAnalysis and friends.  Built in
   Python from PostingFacts; the model never writes these numbers.

3. *The deliverable*          -- MarketBrief, which is what Step 5 asks for.

Design rule followed throughout: the LLM is allowed to *read and classify*,
never to *count or average*.  Every number in the final brief is computed by
`app/scoring.py` from extracted facts, which is why each insight can cite the
exact posting count behind it.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
WorkMode = Literal["remote", "hybrid", "onsite", "unknown"]
SalaryPeriod = Literal["hour", "day", "week", "month", "year", "unknown"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------------------
# 1. Intake
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """A hiring request, normalised out of whatever free text the user typed."""

    role: str = Field(description="The job role exactly as the user expressed it, e.g. 'Data Analyst'.")
    location: str = Field(description="Location as expressed by the user, e.g. 'Bangalore' or 'Texas'.")
    country_code: str = Field(
        default="in",
        description=(
            "Two-letter ISO country code for the location, lower-case. "
            "Infer it from the location: Bangalore -> 'in', Texas -> 'us', Manchester -> 'gb'. "
            "If you genuinely cannot tell, use 'in'."
        ),
    )
    seniority: Seniority = Field(default="unknown", description="Seniority if stated, else 'unknown'.")
    work_mode: WorkMode = Field(default="unknown", description="Remote/hybrid/onsite if stated, else 'unknown'.")
    currency: str | None = Field(
        default=None,
        description="Three-letter currency code if the user stated one, e.g. 'INR'. Null if not stated.",
    )
    extra_details: list[str] = Field(
        default_factory=list,
        description="Any other constraints the user mentioned (industry, shift, contract type).",
    )

    @field_validator("country_code")
    @classmethod
    def _lower_cc(cls, v: str) -> str:
        return (v or "in").strip().lower()[:2]


class ClarifyingQuestion(BaseModel):
    id: str = Field(description="Short stable snake_case id, e.g. 'engineering_discipline'.")
    question: str = Field(description="One specific question, under 25 words.")
    why: str = Field(description="One short clause explaining why the answer changes the search.")
    suggested_answers: list[str] = Field(
        default_factory=list,
        description="2-4 concrete example answers to make it easy for the user to reply.",
    )


class AmbiguityVerdict(BaseModel):
    """Does this request need a clarifying pause?"""

    is_ambiguous: bool = Field(
        description=(
            "True only if answering would materially change which postings we search for. "
            "A missing nice-to-have detail is NOT ambiguity; a role that maps to several "
            "unrelated professions, or a location that could be a whole state or one city, IS."
        )
    )
    reasons: list[str] = Field(default_factory=list, description="Why it is ambiguous. Empty if it is not.")
    questions: list[ClarifyingQuestion] = Field(
        default_factory=list,
        description="Between 1 and 3 questions. Empty list if is_ambiguous is false.",
    )


# ---------------------------------------------------------------------------
# 2. Planning
# ---------------------------------------------------------------------------


class SearchPlan(BaseModel):
    """How the agent intends to query the jobs API."""

    title_variants: list[str] = Field(
        description=(
            "2-5 job-title search strings, most specific first. Use titles employers "
            "actually post, not internal jargon."
        ),
        min_length=1,
    )
    location_query: str = Field(description="Location string to send to the jobs API.")
    country_code: str = Field(description="Two-letter lower-case ISO country code.")
    days_old: int = Field(default=30, ge=1, le=365, description="Only postings newer than this many days.")
    target_postings: int = Field(default=60, ge=1, description="How many postings we want before analysing.")
    exclusions: list[str] = Field(
        default_factory=list, description="Words that would indicate an irrelevant posting."
    )
    rationale: str = Field(description="One or two sentences on why these variants and this radius.")

    def describe(self) -> str:
        return (
            f"Titles: {', '.join(self.title_variants)}\n"
            f"Location: {self.location_query} ({self.country_code.upper()})\n"
            f"Window: last {self.days_old} days | Target: {self.target_postings} postings\n"
            f"Rationale: {self.rationale}"
        )


# ---------------------------------------------------------------------------
# 3. Raw postings (from the jobs tool, not the LLM)
# ---------------------------------------------------------------------------


class Posting(BaseModel):
    """One job posting as returned by the jobs API, normalised to our shape."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    description: str = ""
    url: str = ""
    created: str | None = None  # ISO date string if the API gave one
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_is_predicted: bool = False
    source: str = "adzuna"
    matched_title_variant: str | None = None

    def dedupe_key(self) -> str:
        """Identity for de-duplication.

        Deliberately NOT the API id: aggregators list the same vacancy under
        several ids. Title+company+location catches the real duplicates.
        """
        return "|".join(
            [
                " ".join(self.title.lower().split()),
                " ".join(self.company.lower().split()),
                " ".join(self.location.lower().split()[:2]),
            ]
        )


# ---------------------------------------------------------------------------
# 4. Per-posting extraction (LLM reads, does not count)
# ---------------------------------------------------------------------------


class PostingFacts(BaseModel):
    """What the LLM extracts from a single posting."""

    posting_id: str = Field(description="Echo back the posting's id exactly.")
    is_relevant: bool = Field(
        description="Is this posting genuinely for the requested role? Reject near-misses."
    )
    relevance_note: str = Field(default="", description="If not relevant, one short clause saying why.")
    normalised_title: str = Field(
        default="", description="The title stripped of employer branding, e.g. 'Senior Data Analyst'."
    )
    seniority: Seniority = Field(default="unknown")
    work_mode: WorkMode = Field(default="unknown")
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Concrete, checkable skills and tools named in the posting (max 12). "
            "Name the thing, not the sentence: 'SQL', 'Power BI', 'stakeholder management'. "
            "Do not invent skills that are merely implied."
        ),
    )
    salary_is_stated: bool = Field(
        default=False, description="True only if the posting text or fields give a real pay figure."
    )
    salary_min: float | None = Field(default=None, description="Lower bound as a bare number, no symbols.")
    salary_max: float | None = Field(default=None, description="Upper bound as a bare number, no symbols.")
    salary_currency: str | None = Field(default=None, description="Three-letter code, e.g. 'INR', 'USD'.")
    salary_period: SalaryPeriod = Field(
        default="unknown",
        description="The period the figure is quoted per: hour, day, week, month or year.",
    )


class BatchFindings(BaseModel):
    """One batch's worth of extraction, returned by one LLM call."""

    facts: list[PostingFacts] = Field(default_factory=list)
    notes: list[str] = Field(
        default_factory=list, description="Anything odd about this batch worth flagging in run notes."
    )


# ---------------------------------------------------------------------------
# 5. Deterministic analysis (pure Python -- see app/scoring.py)
# ---------------------------------------------------------------------------


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float
    """Share of the postings that named at least one skill.

    Deliberately NOT a share of all relevant postings. Adzuna's search endpoint
    returns a truncated snippet, so most adverts never had the text to mention a
    skill at all; counting those in the denominator divides every skill by
    postings that could not have contributed, which is how a live run reported
    SQL in 11% of Data Analyst adverts. The base is reported next to the figure.
    """


class EmployerCount(BaseModel):
    employer: str
    postings: int


class SalarySummary(BaseModel):
    currency: str | None = None
    period: Literal["year"] = "year"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    disclosed_postings: int = 0
    disclosure_rate: float = 0.0
    normalisation_notes: list[str] = Field(default_factory=list)


class MergedAnalysis(BaseModel):
    total_fetched: int
    total_analysed: int
    relevant_postings: int
    irrelevant_postings: int
    postings_with_usable_text: int = 0
    """Relevant postings whose description was not a truncated snippet."""
    postings_naming_skills: int = 0
    """Relevant postings that yielded at least one skill. The skill denominator."""
    excluded_examples: list[str] = Field(default_factory=list)
    """A sample of rejected postings with the reason, so exclusions are auditable."""
    predicted_salaries_ignored: int = 0
    """Postings where the jobs API estimated pay rather than the employer stating it."""
    recency_days_median: float | None = None
    postings_last_7_days: int = 0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    distinct_employers: int = 0
    employer_concentration: float = 0.0  # share held by the single largest employer
    top_skills: list[SkillCount] = Field(default_factory=list)
    salary: SalarySummary = Field(default_factory=SalarySummary)
    seniority_mix: dict[str, int] = Field(default_factory=dict)
    work_mode_mix: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 6. The deliverable
# ---------------------------------------------------------------------------


class Insight(BaseModel):
    statement: str = Field(description="One specific finding, with the number in it. Under 30 words.")
    confidence: Confidence = Field(description="High, Medium or Low.")
    supporting_postings: int = Field(description="How many postings this finding is based on.")
    basis: str = Field(description="Which measure it came from, e.g. 'salary disclosure rate'.")


class Recommendations(BaseModel):
    suggested_job_title: str = Field(description="The title most likely to attract this talent pool.")
    salary_band_low: float | None = Field(default=None, description="Recommended band lower bound, annual.")
    salary_band_high: float | None = Field(default=None, description="Recommended band upper bound, annual.")
    salary_currency: str | None = None
    lead_skills: list[str] = Field(
        default_factory=list, description="3-6 skills the job description should lead with, in order."
    )
    notes: list[str] = Field(default_factory=list, description="Caveats a CSM should know before quoting this.")


class HiringOutlook(BaseModel):
    verdict: Outlook
    reason: str = Field(description="One line, grounded in the numbers above.")


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    fetch_attempts: int = 0
    broadened: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    data_quality_warnings: list[str] = Field(default_factory=list)
    excluded_examples: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Step 5 deliverable. Serialised to JSON and rendered to Markdown."""

    role: str
    location: str
    generated_on: date = Field(default_factory=date.today)
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes = Field(default_factory=RunNotes)
    analysis: MergedAnalysis | None = None


class RephrasedInsight(BaseModel):
    """One computed finding, reworded by the model.

    The ``id`` is what keeps a sentence bound to the confidence tag and support
    count it was computed with. An earlier version zipped the model's sentences
    onto the facts by position, so a reordered or merged list silently shifted
    every number by a row -- a pay figure ended up labelled "Low confidence,
    0 postings". Matching on id makes that impossible.
    """

    id: str = Field(description="Copy the id of the finding you are rewording, exactly.")
    statement: str = Field(
        description=(
            "That same finding, reworded for a client to read. One sentence, under 30 "
            "words. Copy every figure exactly as it was given to you, including its "
            "formatting -- do not re-round, re-format or recompute anything."
        )
    )


class BriefNarrative(BaseModel):
    """The *only* part of the brief the LLM writes.

    Numbers are injected afterwards from MergedAnalysis, so the model cannot
    invent a statistic even if it wants to.
    """

    summary: str = Field(description="2-3 sentences. Specific, no filler, no hedging adjectives.")
    insights: list[RephrasedInsight] = Field(
        description=(
            "Reword each finding you were given, one entry per finding, keeping its id. "
            "Do not add findings, drop findings, merge two findings into one, or state a "
            "number that is not in the finding you are rewording."
        ),
        min_length=1,
    )
    suggested_job_title: str
    lead_skills: list[str] = Field(description="3-6 skills, ordered by how prominently to feature them.")
    recommendation_notes: list[str] = Field(default_factory=list)
    outlook_reason: str = Field(description="One line justifying the outlook verdict you were given.")

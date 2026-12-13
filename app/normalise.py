"""Deterministic normalisation of messy posting data.

The assessment calls out two specific kinds of mess:

* skill spelling variants ("Postgres" vs "PostgreSQL") that must be merged
* inconsistent salary data (hourly vs annual, missing entirely)

Both are handled here, in plain Python, with unit tests -- not in a prompt.
An LLM asked to "merge variants" will be inconsistent between batches; a
dictionary plus a normalisation rule gives the same answer every time, and any
figure can be traced back to the rule that produced it.
"""

from __future__ import annotations

import re
import statistics
from datetime import date, datetime
from typing import Iterable

from app.config import settings
from app.schemas import Posting, SalaryPeriod, SalarySummary

# ---------------------------------------------------------------------------
# Source-text quality
# ---------------------------------------------------------------------------

# Adzuna's search endpoint returns a snippet, not the full advert, and marks it
# with a trailing ellipsis. That marker is the reliable signal; the length floor
# is a backstop for sources that truncate silently. This matters because a
# posting with no body text cannot name a skill, so it must not sit in the
# denominator of a skill share.
TRUNCATED_DESCRIPTION_CHARS = 200


def looks_truncated(posting: Posting) -> bool:
    """True when a posting's description is a snippet rather than the full advert."""
    text = (posting.description or "").rstrip()
    if text.endswith(("\u2026", "...")):
        return True
    return len(text) < TRUNCATED_DESCRIPTION_CHARS

# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------

_PUNCT = re.compile(r"[^a-z0-9+#. ]+")


def _slug(raw: str) -> str:
    """Lower-case, strip punctuation, squash whitespace."""
    s = _PUNCT.sub(" ", raw.lower())
    return " ".join(s.split())


def _build_alias_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for canonical, variants in settings.skill_alias_groups.items():
        index[_slug(canonical)] = canonical
        for variant in variants:
            index[_slug(variant)] = canonical
    return index


_ALIAS_INDEX = _build_alias_index()


def canonical_skill(raw: str) -> str | None:
    """Map a raw skill string onto its canonical form.

    Returns ``None`` for strings that are not really skills (too short, or a
    whole sentence the model leaked into the list).
    """
    s = _slug(raw)
    if not s or len(s) < 2:
        return None
    if len(s.split()) > 5:  # a sentence, not a skill
        return None
    if s in _ALIAS_INDEX:
        return _ALIAS_INDEX[s]
    # Singular/plural tolerance: "dashboards" -> "dashboard"
    if s.endswith("s") and s[:-1] in _ALIAS_INDEX:
        return _ALIAS_INDEX[s[:-1]]
    # Unknown skill: title-case it so "power query" and "Power Query" collapse.
    return " ".join(word.capitalize() if word.islower() else word for word in raw.strip().split())


def count_skills(per_posting_skills: Iterable[Iterable[str]], relevant_total: int) -> list[tuple[str, int, float]]:
    """Count skills **once per posting**, as the spec requires.

    Takes an iterable of per-posting skill lists so that a posting naming
    "Postgres" three times still contributes exactly one to PostgreSQL.
    """
    tally: dict[str, int] = {}
    for skills in per_posting_skills:
        unique_here = {c for c in (canonical_skill(s) for s in skills) if c}
        for skill in unique_here:
            tally[skill] = tally.get(skill, 0) + 1
    ordered = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
    denom = max(relevant_total, 1)
    return [(skill, n, round(n / denom, 4)) for skill, n in ordered]


# ---------------------------------------------------------------------------
# Employers
# ---------------------------------------------------------------------------

# Legal and formatting suffixes that make one employer look like several.
_EMPLOYER_SUFFIXES = (
    "corporation", "corp", "incorporated", "inc", "limited", "ltd", "llc", "llp",
    "plc", "pvt", "private", "gmbh", "sa", "bv", "ag", "co", "company", "group",
    "holdings", "technologies", "technology", "solutions", "services", "india",
)


def canonical_employer(raw: str | None) -> str:
    """Collapse employer name variants onto one label.

    A live run reported "Oracle (6)" and "Oracle Corporation (5)" as two
    employers, which both understates concentration and inflates the distinct
    count the hiring outlook depends on.

    The employer's own spelling is preserved -- only trailing legal and filler
    suffixes are dropped -- so "eBay" and "BigCo" survive intact.
    """
    if not raw:
        return ""
    words = raw.split()
    norm = [_PUNCT.sub("", w.lower()) for w in words]
    while len(words) > 1 and norm[-1] in _EMPLOYER_SUFFIXES:
        words.pop()
        norm.pop()
    return " ".join(words).strip(" ,.-") or " ".join(raw.split())


# ---------------------------------------------------------------------------
# Salary
# ---------------------------------------------------------------------------

# Annualisation factors. Stated as assumptions in the brief, because they are
# assumptions: a contractor quoting an hourly rate may not work 2080 hours.
PERIOD_TO_ANNUAL: dict[str, float] = {
    "hour": 2080.0,  # 40h x 52 weeks
    "day": 240.0,  # ~5 days x 48 working weeks
    "week": 48.0,
    "month": 12.0,
    "year": 1.0,
}

# Sanity bounds per currency, used to throw out obvious unit errors (a "salary"
# of 25 INR/year, or 4,000,000 USD/year from a mis-parsed field).
_ANNUAL_BOUNDS: dict[str, tuple[float, float]] = {
    "INR": (120_000, 100_000_000),
    "USD": (15_000, 1_500_000),
    "GBP": (12_000, 1_200_000),
    "EUR": (12_000, 1_200_000),
    "AUD": (20_000, 1_500_000),
    "CAD": (20_000, 1_500_000),
}
_DEFAULT_BOUNDS = (1_000, 100_000_000)


def annualise(value: float | None, period: SalaryPeriod) -> float | None:
    """Convert a pay figure to an annual figure. Unknown period -> unusable."""
    if value is None or value <= 0:
        return None
    factor = PERIOD_TO_ANNUAL.get(period)
    if factor is None:
        return None
    return value * factor


def infer_period(value: float, currency: str | None) -> SalaryPeriod:
    """Guess the period when a posting states a number but not a period.

    Pure heuristic, applied only as a last resort and always recorded as an
    assumption in the brief.
    """
    cur = (currency or "").upper()
    if cur == "INR":
        if value < 2_000:
            return "hour"
        if value < 200_000:
            return "month"
        return "year"
    # Most western currencies
    if value < 200:
        return "hour"
    if value < 20_000:
        return "month"
    return "year"


def plausible_annual(value: float, currency: str | None) -> bool:
    low, high = _ANNUAL_BOUNDS.get((currency or "").upper(), _DEFAULT_BOUNDS)
    return low <= value <= high


def summarise_salaries(
    rows: list[tuple[float | None, float | None, str | None, SalaryPeriod]],
    relevant_total: int,
) -> SalarySummary:
    """Build the compensation section.

    ``rows`` is (min, max, currency, period) per *relevant* posting, including
    rows where nothing was disclosed.

    Reported in a single currency: the most common one in the data. Postings in
    other currencies are excluded rather than FX-converted, because an invented
    exchange rate would make the median untraceable, and the spec asks for one
    currency and one period.
    """
    notes: list[str] = []
    midpoints: list[tuple[float, str]] = []
    inferred_period_count = 0
    dropped_implausible = 0
    currency_tally: dict[str, int] = {}

    for lo, hi, currency, period in rows:
        if lo is None and hi is None:
            continue
        cur = (currency or "").upper() or None
        candidate = [v for v in (lo, hi) if v is not None and v > 0]
        if not candidate:
            continue
        midpoint = sum(candidate) / len(candidate)

        effective_period: SalaryPeriod = period
        if effective_period == "unknown":
            effective_period = infer_period(midpoint, cur)
            inferred_period_count += 1

        annual = annualise(midpoint, effective_period)
        if annual is None:
            continue
        if not plausible_annual(annual, cur):
            dropped_implausible += 1
            continue
        key = cur or "UNKNOWN"
        currency_tally[key] = currency_tally.get(key, 0) + 1
        midpoints.append((annual, key))

    if not midpoints:
        notes.append("No posting disclosed a usable pay figure, so no salary range is reported.")
        return SalarySummary(disclosed_postings=0, disclosure_rate=0.0, normalisation_notes=notes)

    dominant_currency = max(currency_tally.items(), key=lambda kv: kv[1])[0]
    values = sorted(v for v, cur in midpoints if cur == dominant_currency)
    excluded = len(midpoints) - len(values)
    if excluded:
        notes.append(
            f"{excluded} posting(s) quoted pay in another currency and were excluded "
            f"rather than converted, to keep every figure traceable."
        )
    if inferred_period_count:
        notes.append(
            f"{inferred_period_count} posting(s) gave a figure without a period; "
            f"the period was inferred from the magnitude."
        )
    if dropped_implausible:
        notes.append(
            f"{dropped_implausible} posting(s) had pay outside a plausible annual range "
            f"and were treated as data errors."
        )
    notes.append("Hourly, daily, weekly and monthly figures annualised (2080h / 240d / 48w / 12m).")

    if not values:
        return SalarySummary(disclosed_postings=0, disclosure_rate=0.0, normalisation_notes=notes)

    quantiles = _quartiles(values)
    return SalarySummary(
        currency=None if dominant_currency == "UNKNOWN" else dominant_currency,
        period="year",
        median=round(statistics.median(values), 2),
        p25=round(quantiles[0], 2),
        p75=round(quantiles[1], 2),
        disclosed_postings=len(values),
        disclosure_rate=round(len(values) / max(relevant_total, 1), 4),
        normalisation_notes=notes,
    )


def _quartiles(values: list[float]) -> tuple[float, float]:
    """25th and 75th percentile, defined for lists of any length."""
    if len(values) == 1:
        return values[0], values[0]
    if len(values) < 4:
        return min(values), max(values)
    quarts = statistics.quantiles(values, n=4, method="inclusive")
    return quarts[0], quarts[2]


# ---------------------------------------------------------------------------
# Recency
# ---------------------------------------------------------------------------


def days_since(created: str | None, today: date | None = None) -> int | None:
    """Days between a posting's created date and today. ``None`` if unparseable."""
    if not created:
        return None
    today = today or date.today()
    text = created.strip().replace("Z", "+00:00")
    for parse in (
        lambda t: datetime.fromisoformat(t).date(),
        lambda t: datetime.strptime(t[:10], "%Y-%m-%d").date(),
    ):
        try:
            return max((today - parse(text)).days, 0)
        except (ValueError, TypeError):
            continue
    return None

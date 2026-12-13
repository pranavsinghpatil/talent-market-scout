"""Tests for the messy-data handling the assessment calls out explicitly."""

from __future__ import annotations

from datetime import date

import pytest

from app.normalise import (
    annualise,
    canonical_skill,
    count_skills,
    days_since,
    infer_period,
    summarise_salaries,
)


# --- skill variant merging -------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Postgres", "PostgreSQL"),
        ("postgresql", "PostgreSQL"),
        ("PSQL", "PostgreSQL"),
        ("postgre sql", "PostgreSQL"),
        ("JS", "JavaScript"),
        ("java script", "JavaScript"),
        ("k8s", "Kubernetes"),
        ("AWS", "Amazon Web Services"),
        ("advanced excel", "Microsoft Excel"),
        ("sklearn", "scikit-learn"),
    ],
)
def test_known_variants_collapse(raw: str, expected: str) -> None:
    assert canonical_skill(raw) == expected


def test_unknown_skill_is_case_normalised_not_dropped() -> None:
    assert canonical_skill("power query") == "Power Query"
    assert canonical_skill("Power Query") == "Power Query"


def test_non_skills_are_rejected() -> None:
    assert canonical_skill("") is None
    assert canonical_skill("a") is None
    # A whole sentence the model leaked into the skills list.
    assert canonical_skill("the candidate should be able to work independently") is None


def test_skills_counted_once_per_posting() -> None:
    per_posting = [
        ["Postgres", "PostgreSQL", "psql"],  # same skill three ways -> 1
        ["SQL", "Excel"],
        ["sql"],
    ]
    counts = {skill: n for skill, n, _ in count_skills(per_posting, relevant_total=3)}
    assert counts["PostgreSQL"] == 1
    assert counts["SQL"] == 2
    assert counts["Microsoft Excel"] == 1


def test_skill_share_is_of_relevant_postings() -> None:
    result = count_skills([["SQL"], ["SQL"]], relevant_total=4)
    skill, n, share = result[0]
    assert (skill, n) == ("SQL", 2)
    assert share == 0.5


# --- salary normalisation ---------------------------------------------------


def test_annualise_periods() -> None:
    assert annualise(100, "hour") == 208_000
    assert annualise(1000, "month") == 12_000
    assert annualise(50_000, "year") == 50_000
    assert annualise(100, "unknown") is None
    assert annualise(None, "year") is None
    assert annualise(0, "year") is None


@pytest.mark.parametrize(
    "value,currency,expected",
    [
        (500, "INR", "hour"),
        (60_000, "INR", "month"),
        (900_000, "INR", "year"),
        (45, "USD", "hour"),
        (6_000, "USD", "month"),
        (95_000, "USD", "year"),
    ],
)
def test_period_inference(value: float, currency: str, expected: str) -> None:
    assert infer_period(value, currency) == expected


def test_hourly_and_annual_rows_are_comparable_after_annualising() -> None:
    rows = [
        (48.0, 52.0, "USD", "hour"),  # ~104k annual
        (100_000.0, 110_000.0, "USD", "year"),
        (None, None, None, "unknown"),  # did not disclose
    ]
    summary = summarise_salaries(rows, relevant_total=3)
    assert summary.currency == "USD"
    assert summary.period == "year"
    assert summary.disclosed_postings == 2
    assert summary.disclosure_rate == pytest.approx(2 / 3, abs=1e-3)
    assert 100_000 < summary.median < 110_000


def test_no_disclosed_pay_returns_empty_summary_not_a_crash() -> None:
    summary = summarise_salaries([(None, None, None, "unknown")] * 5, relevant_total=5)
    assert summary.median is None
    assert summary.disclosed_postings == 0
    assert summary.disclosure_rate == 0.0
    assert any("No posting disclosed" in note for note in summary.normalisation_notes)


def test_implausible_figures_are_treated_as_data_errors() -> None:
    rows = [
        (25.0, 25.0, "INR", "year"),  # 25 rupees a year -- a parsing error
        (800_000.0, 900_000.0, "INR", "year"),
        (850_000.0, 900_000.0, "INR", "year"),
    ]
    summary = summarise_salaries(rows, relevant_total=3)
    assert summary.disclosed_postings == 2
    assert any("plausible annual range" in note for note in summary.normalisation_notes)


def test_minority_currency_is_excluded_not_converted() -> None:
    rows = [
        (900_000.0, 1_000_000.0, "INR", "year"),
        (950_000.0, 1_050_000.0, "INR", "year"),
        (90_000.0, 100_000.0, "USD", "year"),
    ]
    summary = summarise_salaries(rows, relevant_total=3)
    assert summary.currency == "INR"
    assert summary.disclosed_postings == 2
    assert any("another currency" in note for note in summary.normalisation_notes)


def test_single_sided_range_still_usable() -> None:
    rows = [(None, 1_200_000.0, "INR", "year")]
    summary = summarise_salaries(rows, relevant_total=1)
    assert summary.median == 1_200_000.0


# --- recency ----------------------------------------------------------------


def test_days_since_parses_common_formats() -> None:
    today = date(2026, 1, 31)
    assert days_since("2026-01-01", today) == 30
    assert days_since("2026-01-01T09:30:00Z", today) == 30
    assert days_since(None, today) is None
    assert days_since("not a date", today) is None


def test_future_dates_clamp_to_zero() -> None:
    assert days_since("2030-01-01", date(2026, 1, 1)) == 0


# --- source-text quality ----------------------------------------------------


def test_snippet_descriptions_are_recognised_as_truncated() -> None:
    from app.normalise import looks_truncated
    from app.schemas import Posting

    def p(desc: str) -> Posting:
        return Posting(id="x", title="Data Analyst", description=desc)

    assert looks_truncated(p(""))
    assert looks_truncated(p("Short blurb."))
    assert looks_truncated(p("We are hiring a Data Analyst to join our team…"))
    assert looks_truncated(p("Long enough body text " * 20 + "..."))
    assert not looks_truncated(p("x" * 400))

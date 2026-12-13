"""Tests for confidence tiers, the hiring outlook and the deterministic merge."""

from __future__ import annotations

from app.schemas import (
    BatchFindings,
    MergedAnalysis,
    Posting,
    PostingFacts,
    SalarySummary,
    SkillCount,
)
from app.scoring import (
    build_insights,
    hiring_outlook,
    outlook_caveats,
    merge_batches,
    recommended_band,
    salary_confidence,
    volume_confidence,
)


# --- confidence --------------------------------------------------------------


def test_volume_confidence_tiers() -> None:
    # Strong, consistent evidence across many postings.
    assert volume_confidence(support=60, relevant_total=100) == "High"
    # Enough to be directional.
    assert volume_confidence(support=15, relevant_total=50) == "Medium"
    # Thin.
    assert volume_confidence(support=3, relevant_total=50) == "Low"


def test_high_confidence_needs_share_not_just_volume() -> None:
    """40 postings is a lot, but 40 out of 1000 is still a minority pattern."""
    assert volume_confidence(support=40, relevant_total=1000) == "Low"


def test_high_confidence_needs_volume_not_just_share() -> None:
    """3 out of 4 postings is 75%, but four postings prove very little."""
    assert volume_confidence(support=3, relevant_total=4) == "Low"


def test_salary_confidence_is_gated_on_disclosure() -> None:
    assert salary_confidence(disclosed=40, disclosure_rate=0.50) == "High"
    assert salary_confidence(disclosed=12, disclosure_rate=0.10) == "Medium"
    assert salary_confidence(disclosed=3, disclosure_rate=0.90) == "Low"


def test_many_postings_but_almost_no_pay_data_is_not_high_confidence() -> None:
    """The failure mode this guards against: 300 postings, 4 salaries, 'High'."""
    assert salary_confidence(disclosed=4, disclosure_rate=0.013) == "Low"


# --- hiring outlook -----------------------------------------------------------


def _analysis(**kwargs) -> MergedAnalysis:
    defaults = dict(
        total_fetched=100,
        total_analysed=100,
        relevant_postings=100,
        irrelevant_postings=0,
        postings_last_7_days=5,
        distinct_employers=12,
        postings_with_usable_text=100,
        employer_concentration=0.10,
        salary=SalarySummary(disclosed_postings=50, disclosure_rate=0.50, median=900_000),
    )
    defaults.update(kwargs)
    return MergedAnalysis(**defaults)


def test_deep_market_with_many_employers_is_competitive() -> None:
    """The brief defines Competitive as many employers chasing one profile."""
    verdict, signals = hiring_outlook(_analysis(relevant_postings=150))
    assert verdict == "Competitive"
    assert any("deep market" in s for s in signals)


def test_moderate_market_with_few_employers_is_favourable() -> None:
    verdict, _ = hiring_outlook(_analysis(relevant_postings=40, distinct_employers=4))
    assert verdict == "Favourable"


def test_opaque_pay_alone_does_not_make_a_market_hard_to_fill() -> None:
    """The regression this guards: Data Analyst / Bangalore came back "Hard to
    fill" purely because Indian adverts rarely publish salaries."""
    analysis = _analysis(
        relevant_postings=37,
        distinct_employers=25,
        postings_last_7_days=15,
        salary=SalarySummary(disclosed_postings=3, disclosure_rate=0.08, median=1_600_000),
    )
    verdict, _ = hiring_outlook(analysis)
    assert verdict == "Competitive"
    # ...but it must still be reported next to the verdict.
    assert any("disclose pay" in c for c in outlook_caveats(analysis))


def test_heavy_reposting_in_a_shallow_market_is_hard_to_fill() -> None:
    verdict, signals = hiring_outlook(
        _analysis(relevant_postings=30, postings_last_7_days=20, distinct_employers=3)
    )
    assert verdict == "Hard to fill"
    assert any("reposted" in s for s in signals)


def test_thin_market_with_opaque_pay_is_hard_to_fill() -> None:
    verdict, signals = hiring_outlook(
        _analysis(
            relevant_postings=6,
            salary=SalarySummary(disclosed_postings=0, disclosure_rate=0.0),
        )
    )
    assert verdict == "Hard to fill"
    assert any("only 6 relevant postings" in s for s in signals)


def test_employer_concentration_is_reported_but_does_not_set_the_verdict() -> None:
    """One dominant employer means fewer rivals, not more, so it is a caveat."""
    analysis = _analysis(employer_concentration=0.55, distinct_employers=3)
    verdict, signals = hiring_outlook(analysis)
    assert verdict == "Favourable"
    assert not any("one employer accounts for" in s for s in signals)
    assert any("one employer accounts for" in c for c in outlook_caveats(analysis))


def test_outlook_is_always_exactly_one_of_three() -> None:
    cases = [
        _analysis(),
        _analysis(relevant_postings=1),
        _analysis(relevant_postings=500, postings_last_7_days=400),
        _analysis(salary=SalarySummary(disclosed_postings=0, disclosure_rate=0.0)),
        _analysis(relevant_postings=0, distinct_employers=0),
    ]
    for analysis in cases:
        verdict, _ = hiring_outlook(analysis)
        assert verdict in {"Favourable", "Competitive", "Hard to fill"}


# --- salary band ----------------------------------------------------------------


def test_no_band_is_recommended_on_thin_pay_data() -> None:
    analysis = _analysis(
        salary=SalarySummary(disclosed_postings=3, disclosure_rate=0.03, p25=800_000, p75=1_000_000)
    )
    assert recommended_band(analysis) == (None, None, None)


def test_band_comes_from_the_middle_fifty_percent() -> None:
    analysis = _analysis(
        salary=SalarySummary(
            currency="INR", disclosed_postings=30, disclosure_rate=0.4, p25=812_345, p75=1_034_567
        )
    )
    low, high, currency = recommended_band(analysis)
    assert (low, high, currency) == (812_300, 1_034_600, "INR")


# --- merge -----------------------------------------------------------------------


def _posting(pid: str, company: str = "Acme", title: str = "Data Analyst") -> Posting:
    # Description long enough not to be treated as a truncated snippet.
    return Posting(
        id=pid, title=title, company=company, location="Bangalore",
        created="2026-12-01", description="Full advert body. " * 30,
    )


def _facts(pid: str, relevant: bool = True, skills: list[str] | None = None) -> PostingFacts:
    return PostingFacts(
        posting_id=pid,
        is_relevant=relevant,
        skills=skills if skills is not None else ["SQL", "Excel"],
        salary_is_stated=False,
    )


def test_merge_counts_only_relevant_postings() -> None:
    postings = [_posting("a"), _posting("b"), _posting("c")]
    batches = [
        BatchFindings(facts=[_facts("a"), _facts("b"), _facts("c", relevant=False)]),
    ]
    analysis, _ = merge_batches(batches, postings)
    assert analysis.total_analysed == 3
    assert analysis.relevant_postings == 2
    assert analysis.irrelevant_postings == 1


def test_merge_reports_postings_that_produced_no_extraction() -> None:
    postings = [_posting("a"), _posting("b"), _posting("c")]
    batches = [BatchFindings(facts=[_facts("a")])]
    analysis, warnings = merge_batches(batches, postings)
    assert analysis.relevant_postings == 1
    assert any("produced no usable extraction" in w for w in warnings)


def test_merge_ignores_facts_for_unknown_posting_ids() -> None:
    """A hallucinated posting_id must not inflate the counts."""
    postings = [_posting("a")]
    batches = [BatchFindings(facts=[_facts("a"), _facts("ghost-id")])]
    analysis, _ = merge_batches(batches, postings)
    assert analysis.relevant_postings == 1


def test_merge_handles_zero_postings_without_crashing() -> None:
    analysis, _ = merge_batches([], [])
    assert analysis.relevant_postings == 0
    assert analysis.salary.median is None
    verdict, _ = hiring_outlook(analysis)
    assert verdict == "Hard to fill"


def test_merge_counts_distinct_employers() -> None:
    postings = [
        _posting(str(i), company=c, title=f"Data Analyst {i}")
        for i, c in enumerate(["A", "A", "B", "C", "C", "C"])
    ]
    batches = [BatchFindings(facts=[_facts(p.id) for p in postings])]
    analysis, _ = merge_batches(batches, postings)
    assert analysis.distinct_employers == 3


def test_employer_concentration() -> None:
    postings = [_posting(str(i), company="BigCo") for i in range(6)] + [
        _posting("x", company="SmallCo"), _posting("y", company="TinyCo")
    ]
    # Make every posting distinct so the dedupe key does not collapse them.
    postings = [p.model_copy(update={"title": f"Data Analyst {i}"}) for i, p in enumerate(postings)]
    batches = [BatchFindings(facts=[_facts(p.id) for p in postings])]
    analysis, _ = merge_batches(batches, postings)
    assert analysis.top_employers[0].employer == "BigCo"
    assert analysis.top_employers[0].postings == 6
    assert analysis.employer_concentration == 0.75


# --- insights ------------------------------------------------------------------


def test_insights_always_include_a_pay_statement_even_with_no_pay_data() -> None:
    analysis = _analysis(
        relevant_postings=40,
        salary=SalarySummary(disclosed_postings=0, disclosure_rate=0.0),
    )
    insights = build_insights(analysis)
    pay = [i for i in insights if "pay" in i["statement"].lower()]
    assert pay, "a brief must say something about pay, even if that is 'we don't know'"
    assert pay[0]["confidence"] == "Low"


def test_every_insight_carries_a_support_count() -> None:
    insights = build_insights(_analysis())
    assert insights
    for insight in insights:
        assert "supporting_postings" in insight
        assert isinstance(insight["supporting_postings"], int)
        assert insight["confidence"] in {"High", "Medium", "Low"}
        assert insight["basis"]


# --- source-text quality and auditable exclusions ---------------------------


def _long(pid: str, company: str = "Acme", title: str = "Data Analyst") -> Posting:
    """A posting with a full advert body."""
    return Posting(
        id=pid, title=title, company=company, location="Bangalore",
        created="2026-12-01", description="x" * 900,
    )


def _snippet(pid: str, company: str = "Acme", title: str = "Data Analyst") -> Posting:
    """A posting as Adzuna's search endpoint actually returns it."""
    return Posting(
        id=pid, title=title, company=company, location="Bangalore",
        created="2026-12-01", description="We are looking for a Data Analyst to join…",
    )


def test_skill_share_excludes_snippet_only_postings_from_the_denominator() -> None:
    """The regression: SQL showed as 11% because 26 of 37 adverts had no text.

    A posting that was never given room to mention a skill must not count
    against that skill's share.
    """
    postings = [_long("a"), _long("b", title="Data Analyst B")] + [
        _snippet(str(i), title=f"Data Analyst {i}") for i in range(10)
    ]
    facts = [_facts("a", skills=["SQL"]), _facts("b", skills=["SQL"])] + [
        _facts(str(i), skills=[]) for i in range(10)
    ]
    analysis, warnings = merge_batches([BatchFindings(facts=facts)], postings)

    assert analysis.relevant_postings == 12
    assert analysis.postings_with_usable_text == 2
    sql = next(s for s in analysis.top_skills if s.skill == "SQL")
    assert sql.postings == 2
    assert sql.share == 1.0, "2 of the 2 readable postings, not 2 of 12"
    assert any("truncated snippet" in w for w in warnings)


def test_predicted_salaries_are_not_counted_as_disclosed() -> None:
    """An API estimate is not an employer's advertised figure."""
    real = _long("real")
    guess = _long("guess", title="Data Analyst G").model_copy(
        update={"salary_is_predicted": True}
    )
    facts = [
        PostingFacts(posting_id="real", is_relevant=True, salary_is_stated=True,
                     salary_min=900_000, salary_max=1_100_000,
                     salary_currency="INR", salary_period="year"),
        PostingFacts(posting_id="guess", is_relevant=True, salary_is_stated=True,
                     salary_min=5_000_000, salary_max=6_000_000,
                     salary_currency="INR", salary_period="year"),
    ]
    analysis, warnings = merge_batches([BatchFindings(facts=facts)], [real, guess])

    assert analysis.salary.disclosed_postings == 1
    assert analysis.predicted_salaries_ignored == 1
    assert analysis.salary.median == 1_000_000, "the estimate must not move the median"
    assert any("salary estimate" in w for w in warnings)


def test_exclusions_are_reported_so_the_judgement_can_be_checked() -> None:
    keep = _long("keep")
    drop = _long("drop", company="DataCo", title="Data Entry Operator")
    facts = [
        _facts("keep"),
        PostingFacts(posting_id="drop", is_relevant=False,
                     relevance_note="data entry, not analysis"),
    ]
    analysis, warnings = merge_batches([BatchFindings(facts=facts)], [keep, drop])

    assert analysis.irrelevant_postings == 1
    assert len(analysis.excluded_examples) == 1
    sample = analysis.excluded_examples[0]
    assert "Data Entry Operator" in sample and "DataCo" in sample
    assert "data entry, not analysis" in sample
    assert any("judged off-role" in w for w in warnings)


def test_skill_insight_names_its_denominator() -> None:
    """A share is meaningless without the base it was computed over."""
    analysis = _analysis(
        relevant_postings=37,
        postings_with_usable_text=11,
        top_skills=[SkillCount(skill="SQL", postings=4, share=4 / 11)],
    )
    skills = [i for i in build_insights(analysis) if "skills" in i["statement"]]
    assert skills, "a brief must say something about skills"
    assert "11 postings with a full description" in skills[0]["statement"]

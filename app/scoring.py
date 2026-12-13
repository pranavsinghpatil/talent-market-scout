"""Deterministic analysis: merge, confidence tiers and hiring outlook.

This module is the answer to "every number traces back to real postings".
Nothing in here calls an LLM. Given the same extracted facts it produces the
same brief, which means:

* I can unit-test it (see tests/test_scoring.py).
* In the live walkthrough I can point at any figure in the brief and name the
  postings behind it.
* The confidence tag on an insight is a *function of evidence*, not a vibe the
  model picked.

Thresholds come from app/config.py so they are visible and arguable in one place.
"""

from __future__ import annotations

import statistics
from collections import Counter

from app.config import settings
from app.normalise import count_skills, days_since, looks_truncated, summarise_salaries
from app.schemas import (
    BatchFindings,
    Confidence,
    EmployerCount,
    HiringOutlook,
    MergedAnalysis,
    Outlook,
    Posting,
    PostingFacts,
    SkillCount,
)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def merge_batches(
    batches: list[BatchFindings],
    postings: list[Posting],
) -> tuple[MergedAnalysis, list[str]]:
    """Fold every batch's facts into one analysis.

    Returns the analysis plus any data-quality warnings worth surfacing in the
    brief's run notes.
    """
    warnings: list[str] = []
    for batch in batches:
        warnings.extend(batch.notes)

    by_id: dict[str, Posting] = {p.id: p for p in postings}
    facts: dict[str, PostingFacts] = {}
    for batch in batches:
        for fact in batch.facts:
            # Last write wins, but a posting should only appear in one batch.
            facts[fact.posting_id] = fact

    analysed = [f for f in facts.values() if f.posting_id in by_id]
    missing = len(postings) - len(analysed)
    if missing > 0:
        warnings.append(
            f"{missing} fetched posting(s) produced no usable extraction "
            f"(batch failure or model omission) and are excluded from all figures."
        )

    relevant = [f for f in analysed if f.is_relevant]
    rejected = [f for f in analysed if not f.is_relevant]
    irrelevant_count = len(rejected)
    relevant_total = len(relevant)

    # Exclusions are the biggest single risk in this pipeline, so they are
    # reported rather than silently dropped: a reader can sanity-check the
    # judgement instead of trusting it.
    excluded_examples = [
        f"{by_id[f.posting_id].title} at {by_id[f.posting_id].company or 'unknown employer'}"
        + (f" - {f.relevance_note}" if f.relevance_note else "")
        for f in rejected[:6]
        if f.posting_id in by_id
    ]
    if irrelevant_count:
        warnings.append(
            f"{irrelevant_count} of {len(analysed)} postings were judged off-role and "
            f"excluded from every figure; a sample is listed in the brief so the "
            f"judgement can be checked."
        )

    # --- employers --------------------------------------------------------
    employer_tally = Counter(
        (by_id[f.posting_id].company or "Unknown").strip()
        for f in relevant
        if by_id[f.posting_id].company
    )
    employer_tally.pop("Unknown", None)
    top_employers = [EmployerCount(employer=name, postings=n) for name, n in employer_tally.most_common(8)]
    distinct_employers = len(employer_tally)
    concentration = (
        round(employer_tally.most_common(1)[0][1] / relevant_total, 4)
        if employer_tally and relevant_total
        else 0.0
    )

    # --- recency ----------------------------------------------------------
    ages = [d for d in (days_since(by_id[f.posting_id].created) for f in relevant) if d is not None]
    recency_median = round(statistics.median(ages), 1) if ages else None
    last_7 = sum(1 for d in ages if d <= 7)
    if relevant_total and not ages:
        warnings.append("No posting carried a usable date, so recency figures are omitted.")

    # --- skills -----------------------------------------------------------
    # Only postings with real text can contribute skills, so only those form the
    # denominator. Including snippet-only adverts would divide every skill by
    # postings that never had room to mention it.
    with_text = [f for f in relevant if not looks_truncated(by_id[f.posting_id])]
    usable_text_total = len(with_text)
    snippet_only = relevant_total - usable_text_total
    if snippet_only:
        warnings.append(
            f"{snippet_only} of {relevant_total} relevant postings returned only a "
            f"truncated snippet from the jobs API. Skill shares are computed over the "
            f"{usable_text_total} postings with full text and are floors, not estimates."
        )
    top_skills = [
        SkillCount(skill=skill, postings=n, share=share)
        for skill, n, share in count_skills(
            (f.skills for f in with_text), max(usable_text_total, 1)
        )[:15]
    ]

    # --- compensation ------------------------------------------------------
    # A predicted figure is the jobs API's own estimate, not something an employer
    # advertised. Counting it as disclosed would inflate the disclosure rate and
    # turn the median into a model of a model -- the worst failure mode here,
    # because a CSM quotes that band to a client.
    predicted_ignored = sum(
        1
        for f in relevant
        if f.salary_is_stated and by_id[f.posting_id].salary_is_predicted
    )
    if predicted_ignored:
        warnings.append(
            f"{predicted_ignored} posting(s) carried a jobs-API salary estimate rather "
            f"than an employer-stated figure and were excluded from pay figures."
        )
    salary_rows = [
        (f.salary_min, f.salary_max, f.salary_currency, f.salary_period)
        for f in relevant
        if f.salary_is_stated and not by_id[f.posting_id].salary_is_predicted
    ]
    # Pad with non-disclosing postings so the disclosure rate is honest.
    salary_rows += [(None, None, None, "unknown")] * (relevant_total - len(salary_rows))
    salary = summarise_salaries(salary_rows, relevant_total)

    analysis = MergedAnalysis(
        total_fetched=len(postings),
        total_analysed=len(analysed),
        relevant_postings=relevant_total,
        irrelevant_postings=irrelevant_count,
        postings_with_usable_text=usable_text_total,
        excluded_examples=excluded_examples,
        predicted_salaries_ignored=predicted_ignored,
        recency_days_median=recency_median,
        postings_last_7_days=last_7,
        top_employers=top_employers,
        distinct_employers=distinct_employers,
        employer_concentration=concentration,
        top_skills=top_skills,
        salary=salary,
        seniority_mix=dict(Counter(f.seniority for f in relevant).most_common()),
        work_mode_mix=dict(Counter(f.work_mode for f in relevant).most_common()),
    )
    return analysis, warnings


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------


def volume_confidence(support: int, relevant_total: int) -> Confidence:
    """Confidence for a count-based insight (skills, employers, work mode).

    High   -- a lot of postings agree, and they are a real share of the market.
    Medium -- enough to be directional.
    Low    -- thin; say so.
    """
    share = support / relevant_total if relevant_total else 0.0
    if (
        support >= settings.confidence_high_min_support
        and share >= settings.confidence_high_min_share
    ):
        return "High"
    if (
        support >= settings.confidence_medium_min_support
        and share >= settings.confidence_medium_min_share
    ):
        return "Medium"
    return "Low"


def salary_confidence(disclosed: int, disclosure_rate: float) -> Confidence:
    """Confidence for a pay insight.

    Pay is different from everything else: 200 postings are worthless if only
    three of them state a salary. So this is gated on disclosure, not volume.
    """
    if (
        disclosed >= settings.salary_high_min_disclosed
        and disclosure_rate >= settings.salary_high_min_disclosure_rate
    ):
        return "High"
    if disclosed >= settings.salary_medium_min_disclosed:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Hiring outlook
# ---------------------------------------------------------------------------


def hiring_outlook(analysis: MergedAnalysis) -> tuple[Outlook, list[str]]:
    """Pick exactly one outlook, and return the signals that drove it.

    The assessment defines the three verdicts as:

      Favourable   plenty of talent relative to demand
      Competitive  many employers chasing the same profile
      Hard to fill scarce talent or high demand

    An important honesty point: this pipeline measures *demand* (job postings).
    It has no candidate-side data at all, so "plenty of talent relative to
    demand" is inferred from demand alone. That limitation is in the write-up.

    The ladder, in order:

    1. Too few relevant postings to source from -> Hard to fill.
    2. Half or more of the market posted in the last week, in a market that is
       not deep -> roles are being reposted -> Hard to fill.
    3. A deep market, or demand spread across many distinct employers ->
       literally "many employers chasing the same profile" -> Competitive.
    4. Otherwise -> Favourable.

    Pay disclosure and employer concentration are deliberately NOT scored here.
    They are reported alongside the verdict, because neither measures talent
    scarcity: non-disclosure is near-universal in some markets, and a single
    dominant employer means fewer rivals, not more.
    """
    signals: list[str] = []
    total = analysis.relevant_postings

    if total == 0:
        return "Hard to fill", ["no relevant postings were found at all"]

    churn = analysis.postings_last_7_days / total
    deep = total >= settings.outlook_deep_market_postings
    thin = total < settings.outlook_thin_market_postings

    if thin:
        return "Hard to fill", [
            f"only {total} relevant postings found, too thin a market to source from reliably"
        ]

    if churn >= 0.5 and not deep:
        return "Hard to fill", [
            f"{analysis.postings_last_7_days} of {total} postings went live in the last "
            f"7 days, which in a market this size suggests roles are being reposted"
        ]

    if deep:
        signals.append(f"a deep market of {total} relevant postings")
    if analysis.distinct_employers >= 8:
        signals.append(f"{analysis.distinct_employers} distinct employers hiring the same profile")
    if deep or analysis.distinct_employers >= 8:
        return "Competitive", signals

    return "Favourable", [
        f"{total} relevant postings across {analysis.distinct_employers} employers, "
        f"with no sign of reposting pressure"
    ]


def outlook_caveats(analysis: MergedAnalysis) -> list[str]:
    """Facts reported next to the verdict that deliberately do not change it."""
    out: list[str] = []
    if analysis.salary.disclosure_rate < 0.20:
        out.append(
            f"only {analysis.salary.disclosure_rate:.0%} of postings disclose pay, so ad "
            f"quality matters more than the band itself"
        )
    if analysis.employer_concentration >= settings.outlook_concentrated_employer_share:
        out.append(
            f"one employer accounts for {analysis.employer_concentration:.0%} of postings"
        )
    return out


def outlook_with_reason(analysis: MergedAnalysis, model_reason: str | None = None) -> HiringOutlook:
    """Verdict is deterministic; the one-line reason may be phrased by the LLM."""
    verdict, signals = hiring_outlook(analysis)
    fallback = "; ".join(signals[:2]) if signals else "balanced supply and demand"
    reason = (model_reason or fallback).strip()
    caveats = outlook_caveats(analysis)
    if caveats:
        reason = f"{reason.rstrip('.')}. Note: {'; '.join(caveats)}."
    return HiringOutlook(verdict=verdict, reason=reason)


# ---------------------------------------------------------------------------
# Insight assembly
# ---------------------------------------------------------------------------


def build_insights(analysis: MergedAnalysis) -> list[dict]:
    """Derive the factual backbone of each insight.

    Returns dicts of {statement, confidence, supporting_postings, basis}. The
    LLM may rewrite ``statement`` for readability, but confidence and support
    counts come from here and are not negotiable.
    """
    out: list[dict] = []
    total = analysis.relevant_postings

    # 1. Demand
    out.append(
        {
            "statement": (
                f"{total} relevant postings are live, "
                + (
                    f"with a median age of {analysis.recency_days_median:.0f} days"
                    if analysis.recency_days_median is not None
                    else "though posting dates were largely unavailable"
                )
                + "."
            ),
            "confidence": volume_confidence(total, max(total, 1)),
            "supporting_postings": total,
            "basis": "relevant posting count and median age",
        }
    )

    # 2. Top employers
    if analysis.top_employers:
        top = analysis.top_employers[0]
        out.append(
            {
                "statement": (
                    f"{top.employer} is the most active employer with {top.postings} postings, "
                    f"{analysis.employer_concentration:.0%} of the market."
                ),
                "confidence": volume_confidence(top.postings, total),
                "supporting_postings": top.postings,
                "basis": "employer posting counts",
            }
        )

    # 3. Skills
    if not analysis.top_skills and analysis.relevant_postings:
        out.append(
            {
                "statement": (
                    f"No skill ranking can be given: every one of the {total} relevant "
                    f"postings came back as a truncated snippet, with no requirements text "
                    f"to read."
                    if analysis.postings_with_usable_text == 0
                    else f"No skills were named in the {total} relevant postings."
                ),
                "confidence": "Low",
                "supporting_postings": 0,
                "basis": "postings with a readable description",
            }
        )
    if analysis.top_skills:
        lead = analysis.top_skills[0]
        named = ", ".join(s.skill for s in analysis.top_skills[:3])
        denom = analysis.postings_with_usable_text or total
        out.append(
            {
                "statement": (
                    f"The most requested skills are {named}; "
                    f"{lead.skill} appears in {lead.postings} of the {denom} postings "
                    f"with a full description ({lead.share:.0%})."
                ),
                "confidence": volume_confidence(lead.postings, denom),
                "supporting_postings": lead.postings,
                "basis": f"skill frequency across {denom} postings with full text",
            }
        )

    # 4. Compensation
    sal = analysis.salary
    if sal.median is not None:
        cur = sal.currency or ""
        # p25/p75 collapse to the median when only one figure was disclosed.
        spread = (
            f" (middle 50%: {sal.p25:,.0f}-{sal.p75:,.0f})"
            if sal.p25 is not None and sal.p75 is not None
            else ""
        )
        out.append(
            {
                "statement": (
                    f"Median advertised pay is {cur} {sal.median:,.0f} per year"
                    f"{spread}, "
                    f"from the {sal.disclosed_postings} postings that disclose pay "
                    f"({sal.disclosure_rate:.0%})."
                ),
                "confidence": salary_confidence(sal.disclosed_postings, sal.disclosure_rate),
                "supporting_postings": sal.disclosed_postings,
                "basis": "annualised midpoint of disclosed salary ranges",
            }
        )
    else:
        out.append(
            {
                "statement": (
                    f"No usable pay data: none of the {total} relevant postings disclosed a salary, "
                    f"so no band can be quoted from this evidence."
                ),
                "confidence": "Low",
                "supporting_postings": 0,
                "basis": "salary disclosure rate",
            }
        )

    # 5. Work mode, only when it is actually informative
    modes = {k: v for k, v in analysis.work_mode_mix.items() if k != "unknown"}
    if modes and total:
        mode, count = max(modes.items(), key=lambda kv: kv[1])
        if count / total >= 0.25:
            out.append(
                {
                    "statement": f"{count} of {total} postings are {mode} ({count / total:.0%}).",
                    "confidence": volume_confidence(count, total),
                    "supporting_postings": count,
                    "basis": "work-mode classification",
                }
            )

    return out


def recommended_band(analysis: MergedAnalysis) -> tuple[float | None, float | None, str | None]:
    """Suggest a salary band from the middle 50% of disclosed pay.

    Returns ``(None, None, None)`` when the evidence will not support a band --
    quoting a band off three postings would be the single most damaging thing
    this agent could do to a CSM's credibility.
    """
    sal = analysis.salary
    if sal.p25 is None or sal.p75 is None:
        return None, None, None
    if sal.disclosed_postings < settings.salary_medium_min_disclosed:
        return None, None, None
    return round(sal.p25, -2), round(sal.p75, -2), sal.currency

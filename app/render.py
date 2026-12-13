"""Render a MarketBrief to Markdown.

The spec asks for the brief "as JSON and as readable Markdown". JSON comes free
from Pydantic; this module is the readable half. It is a pure function of the
brief, so the Markdown and the JSON can never disagree.
"""

from __future__ import annotations

from app.schemas import MarketBrief

_OUTLOOK_NOTE = {
    "Favourable": "plenty of talent relative to demand",
    "Competitive": "many employers chasing the same profile",
    "Hard to fill": "scarce talent or high demand",
}


def _money(value: float | None, currency: str | None) -> str:
    if value is None:
        return "not disclosed"
    prefix = f"{currency} " if currency else ""
    return f"{prefix}{value:,.0f}"


def brief_to_markdown(brief: MarketBrief) -> str:
    a = brief.analysis
    lines: list[str] = []

    lines.append(f"# Talent Market Brief — {brief.role}, {brief.location}")
    lines.append("")
    lines.append(f"*Generated {brief.generated_on.isoformat()}*")
    lines.append("")

    # --- summary ----------------------------------------------------------
    lines.append("## Summary")
    lines.append("")
    lines.append(brief.summary)
    lines.append("")

    # --- outlook -----------------------------------------------------------
    outlook = brief.hiring_outlook
    lines.append("## Hiring outlook")
    lines.append("")
    lines.append(f"**{outlook.verdict}** — {outlook.reason}")
    lines.append("")
    lines.append(f"<sub>{outlook.verdict}: {_OUTLOOK_NOTE.get(outlook.verdict, '')}.</sub>")
    lines.append("")

    # --- insights -----------------------------------------------------------
    lines.append("## Insights")
    lines.append("")
    if brief.insights:
        lines.append("| Confidence | Postings | Finding |")
        lines.append("|---|---:|---|")
        for ins in brief.insights:
            statement = ins.statement.replace("|", "\\|")
            lines.append(
                f"| {ins.confidence} | {ins.supporting_postings} | {statement} |"
            )
    else:
        lines.append("_No insights could be produced from the available postings._")
    lines.append("")

    # --- recommendations -------------------------------------------------
    rec = brief.recommendations
    lines.append("## Recommendations")
    lines.append("")
    lines.append(f"- **Suggested job title:** {rec.suggested_job_title}")
    if rec.salary_band_low is not None and rec.salary_band_high is not None:
        lines.append(
            f"- **Salary band:** {_money(rec.salary_band_low, rec.salary_currency)} – "
            f"{_money(rec.salary_band_high, rec.salary_currency)} per year "
            f"(middle 50% of disclosed pay)"
        )
    else:
        lines.append("- **Salary band:** not recommended — see notes")
    if rec.lead_skills:
        lines.append(f"- **Lead the job description with:** {', '.join(rec.lead_skills)}")
    for note in rec.notes:
        lines.append(f"- _{note}_")
    lines.append("")

    # --- evidence -----------------------------------------------------------
    if a:
        lines.append("## Evidence")
        lines.append("")
        lines.append("### Demand")
        lines.append("")
        lines.append(f"- Relevant postings: **{a.relevant_postings}** of {a.total_analysed} analysed")
        if a.irrelevant_postings:
            lines.append(f"- Rejected as off-role: {a.irrelevant_postings}")
        if a.relevant_postings:
            lines.append(
                f"- Full descriptions (not API snippets): "
                f"{a.postings_with_usable_text} of {a.relevant_postings}; "
                f"{a.postings_naming_skills} postings named at least one skill"
            )
        if a.recency_days_median is not None:
            lines.append(
                f"- Median posting age: {a.recency_days_median:.0f} days "
                f"({a.postings_last_7_days} posted in the last 7 days)"
            )
        if a.top_employers:
            top = ", ".join(f"{e.employer} ({e.postings})" for e in a.top_employers[:5])
            lines.append(f"- Top hiring employers: {top}")
            lines.append(
                f"- {a.distinct_employers} distinct employers; largest holds "
                f"{a.employer_concentration:.0%} of postings"
            )
        lines.append("")

        lines.append("### Compensation")
        lines.append("")
        s = a.salary
        if s.median is not None:
            lines.append(f"- Median: **{_money(s.median, s.currency)}** per year")
            lines.append(f"- Middle 50%: {_money(s.p25, s.currency)} – {_money(s.p75, s.currency)}")
        else:
            lines.append("- No usable pay figures were disclosed.")
        lines.append(
            f"- Disclosure: {s.disclosed_postings} of {a.relevant_postings} postings "
            f"({s.disclosure_rate:.0%})"
        )
        if a.predicted_salaries_ignored:
            lines.append(
                f"- Excluded {a.predicted_salaries_ignored} jobs-API salary estimate(s): "
                f"only employer-stated pay is counted"
            )
        for note in s.normalisation_notes:
            lines.append(f"- _{note}_")
        lines.append("")

        if a.top_skills:
            lines.append("### Most-requested skills")
            lines.append("")
            lines.append("| Skill | Postings | Share |")
            lines.append("|---|---:|---:|")
            for skill in a.top_skills[:12]:
                lines.append(f"| {skill.skill} | {skill.postings} | {skill.share:.0%} |")
            lines.append("")
            lines.append(
                f"<sub>Counted once per posting, over the {a.postings_naming_skills} postings "
                f"that named at least one skill; spelling variants merged. The jobs API "
                f"returns truncated snippets, so these shares are floors, not estimates.</sub>"
            )
            lines.append("")

        if a.seniority_mix or a.work_mode_mix:
            lines.append("### Role mix")
            lines.append("")
            if a.seniority_mix:
                lines.append(
                    "- Seniority: " + ", ".join(f"{k} {v}" for k, v in a.seniority_mix.items())
                )
            if a.work_mode_mix:
                lines.append(
                    "- Work mode: " + ", ".join(f"{k} {v}" for k, v in a.work_mode_mix.items())
                )
            lines.append("")

    # --- run notes -----------------------------------------------------------
    rn = brief.run_notes
    lines.append("## Run notes")
    lines.append("")
    if rn.questions_asked:
        lines.append("**Clarifying questions asked**")
        lines.append("")
        for q in rn.questions_asked:
            lines.append(f"- {q}")
        lines.append("")
        if rn.answers_given:
            lines.append("**Answers given**")
            lines.append("")
            for ans in rn.answers_given:
                lines.append(f"- {ans}")
            lines.append("")
    else:
        lines.append("- No clarification was needed; the request was unambiguous.")

    lines.append(
        f"- Postings fetched: {rn.postings_fetched} | analysed: {rn.postings_analysed} "
        f"| fetch attempts: {rn.fetch_attempts}"
    )
    for item in rn.broadened:
        lines.append(f"- Broadened: {item}")
    for item in rn.assumptions:
        lines.append(f"- Assumption: {item}")
    for item in rn.data_quality_warnings:
        lines.append(f"- Data quality: {item}")
    if rn.excluded_examples:
        lines.append("")
        lines.append("**Sample of postings excluded as off-role**")
        lines.append("")
        for item in rn.excluded_examples:
            lines.append(f"- {item}")
        lines.append("")
    for item in rn.errors:
        lines.append(f"- Error handled: {item}")
    lines.append("")

    return "\n".join(lines)


def attach_markdown(state_update: dict, brief: MarketBrief) -> dict:
    state_update["brief_markdown"] = brief_to_markdown(brief)
    return state_update

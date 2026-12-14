"""An offline test double for the LLM.

**This is a test fixture, not part of the agent.** It exists so that the test
suite and a first-time clone can exercise the whole graph -- including both
interrupts, the broaden-and-retry loop and the parallel batch fan-out -- without
any API key and without network access.

Activate it with ``LLM_MODEL=stub:offline`` in ``.env``. Any other value routes
to a real provider via ``init_chat_model``.

It is deliberately dumb: simple keyword rules, no cleverness. If a brief looks
good with the stub, that tells you the *plumbing* works; it tells you nothing
about prompt quality. Committed sample runs are generated against a real model.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

STUB_PREFIX = "stub:"

_ENGINEERING_DISCIPLINES = ("software", "civil", "mechanical", "electrical", "chemical")


def is_stub(model_id: str) -> bool:
    return model_id.startswith(STUB_PREFIX)


def _parse_role_location(text: str) -> tuple[str, str]:
    match = re.search(r"Hiring request:\s*(.+)", text)
    body = match.group(1) if match else text
    parts = [p.strip() for p in re.split(r"[,\n]", body) if p.strip()]
    role = parts[0] if parts else "unspecified role"
    location = parts[1] if len(parts) > 1 else "unspecified"
    return role, location


def _country_for(location: str) -> str:
    loc = location.lower()
    if any(c in loc for c in ("bangalore", "bengaluru", "mumbai", "pune", "delhi", "india", "hyderabad")):
        return "in"
    if any(c in loc for c in ("texas", "austin", "new york", "california", "usa", "united states")):
        return "us"
    if any(c in loc for c in ("london", "manchester", "uk", "united kingdom")):
        return "gb"
    return "in"


def respond(schema: type[BaseModel], system_prompt: str, user_prompt: str) -> BaseModel:
    """Return a plausible instance of ``schema`` using keyword rules only."""
    name = schema.__name__

    if name == "HiringRequest":
        # Two callers: the initial parse, and the post-clarification merge.
        if "Current request as JSON:" in user_prompt:
            return _stub_merge_answers(schema, user_prompt)
        role, location = _parse_role_location(user_prompt)
        return schema(role=role, location=location, country_code=_country_for(location))

    if name == "AmbiguityVerdict":
        role_line = re.search(r"Role:\s*(.+)", user_prompt)
        loc_line = re.search(r"Location:\s*(.+)", user_prompt)
        role = (role_line.group(1) if role_line else "").strip().lower()
        location = (loc_line.group(1) if loc_line else "").strip().lower()
        flags_line = re.search(r"Rule-based signals already detected:\s*(.+)", user_prompt)
        has_flags = bool(flags_line and "none" not in flags_line.group(1).lower())

        if not has_flags:
            return schema(is_ambiguous=False, reasons=[], questions=[])

        questions: list[dict[str, Any]] = []
        if role.split() and role.split()[0] in {"engineer", "engineering", "developer", "analyst", "manager"}:
            questions.append(
                {
                    "id": "discipline",
                    "question": f"Which {role} discipline do you mean?",
                    "why": "It changes which job titles we search for.",
                    "suggested_answers": list(_ENGINEERING_DISCIPLINES[:4]),
                }
            )
        # Follow the rule that actually fired rather than a list of our own, so
        # an offline run asks the same questions a real model would.
        if flags_line and "whole region" in flags_line.group(1):
            questions.append(
                {
                    "id": "city_or_state",
                    "question": "Do you want the whole region, or one city?",
                    "why": "A state-wide market and a single city market pay differently.",
                    "suggested_answers": ["whole region", "the largest hub", "one city I name"],
                }
            )
        if not questions:
            questions.append(
                {
                    "id": "scope",
                    "question": "Could you narrow the role or the location?",
                    "why": "The search titles depend on it.",
                    "suggested_answers": [],
                }
            )
        return schema(
            is_ambiguous=True,
            reasons=[flags_line.group(1).strip() if flags_line else "ambiguous request"],
            questions=questions[:3],
        )

    if name == "SearchPlan":
        role_line = re.search(r"Role:\s*(.+)", user_prompt)
        loc_line = re.search(r"Location:\s*(.+)", user_prompt)
        cc_line = re.search(r"Country code:\s*(.+)", user_prompt)
        role = (role_line.group(1) if role_line else "Analyst").strip()
        location = (loc_line.group(1) if loc_line else "Bangalore").strip()
        cc = (cc_line.group(1) if cc_line else "in").strip()[:2]
        base = role
        variants = [base]
        low = base.lower()
        if "data analyst" in low:
            variants += ["Business Analyst", "Analytics Analyst"]
        elif "software" in low:
            variants += ["Backend Developer", "Full Stack Developer"]
        elif "civil" in low:
            variants += ["Site Engineer", "Structural Engineer"]
        elif "mechanical" in low:
            variants += ["Design Engineer", "Production Engineer"]
        return schema(
            title_variants=variants[:3],
            location_query=location,
            country_code=cc,
            days_old=30,
            target_postings=60,
            exclusions=["intern", "trainee"] if "intern" not in low else [],
            rationale="Stub plan: literal title plus the two most common adjacent titles.",
        )

    if name == "BatchFindings":
        return _stub_batch(schema, user_prompt)

    if name == "BriefNarrative":
        # The prompt lists findings as "- id=<id> | <statement>". Echo them back
        # unchanged, which is exactly what the real model is asked to do apart
        # from the rewording.
        findings = re.findall(r"^- id=(\S+) \| (.+)$", user_prompt, re.M)
        verdict = re.search(r"Hiring outlook verdict[^:]*:\s*(.+)", user_prompt)
        role = re.search(r"Role:\s*(.+)", user_prompt)
        skills_line = re.search(r"Top skills in the data[^:]*:\s*(.+)", user_prompt)
        skills = (
            [sk.strip() for sk in skills_line.group(1).split(",") if sk.strip() != "none"]
            if skills_line
            else []
        )
        return schema(
            summary=(
                " ".join(stmt for _, stmt in findings[:2])
                or "No postings were analysed."
            ),
            insights=[{"id": fid, "statement": stmt} for fid, stmt in findings]
            or [{"id": "demand", "statement": "No findings available."}],
            suggested_job_title=(role.group(1).strip() if role else "Analyst"),
            lead_skills=skills[:5],
            recommendation_notes=["Generated by the offline stub model; wording is not representative."],
            outlook_reason=(
                f"Scored as {verdict.group(1).strip()}" if verdict else "Insufficient signal"
            ),
        )

    # Unknown schema: build the cheapest valid instance we can.
    return schema()  # type: ignore[call-arg]


def _stub_merge_answers(schema: type[BaseModel], user_prompt: str) -> BaseModel:
    """Fold clarifying answers into the request, the dumb way.

    A discipline answer is prefixed onto the role; a city answer replaces the
    location. Enough to exercise the resume path offline.
    """
    import json

    json_match = re.search(r"Current request as JSON:\s*(\{.*?\n\})", user_prompt, re.S)
    try:
        current = json.loads(json_match.group(1)) if json_match else {}
    except (json.JSONDecodeError, AttributeError):
        current = {}

    role = str(current.get("role") or "unspecified role")
    location = str(current.get("location") or "unspecified")

    answers = [a.strip() for a in re.findall(r"^A:\s*(.+)$", user_prompt, re.M) if a.strip()]
    for answer in answers:
        low = answer.lower()
        if any(d in low for d in _ENGINEERING_DISCIPLINES) and low not in role.lower():
            discipline = next(d for d in _ENGINEERING_DISCIPLINES if d in low)
            role = f"{discipline.capitalize()} {role}".strip()
        elif low in ("whole region", "whole state", "statewide", "entire state"):
            continue
        elif len(answer.split()) <= 3:
            location = answer

    current.update({"role": role, "location": location, "country_code": _country_for(location)})
    current.pop("currency", None) if current.get("currency") in ("", None) else None
    try:
        return schema.model_validate(current)
    except Exception:  # noqa: BLE001
        return schema(role=role, location=location, country_code=_country_for(location))


def _stub_batch(schema: type[BaseModel], user_prompt: str) -> BaseModel:
    """Extract facts with regex instead of a model."""
    from app.schemas import PostingFacts

    role_match = re.search(r"Requested role:\s*(.+)", user_prompt)
    role_words = {w for w in (role_match.group(1) if role_match else "").lower().split() if len(w) > 3}

    blocks = user_prompt.split("--- posting_id: ")[1:]
    facts: list[PostingFacts] = []
    for block in blocks:
        pid = block.split("\n", 1)[0].strip()
        title = (re.search(r"Title:\s*(.+)", block) or re.search(r"(^)", block)).group(1) if re.search(r"Title:\s*(.+)", block) else ""
        desc_match = re.search(r"Description:\s*(.+)", block, re.S)
        description = desc_match.group(1) if desc_match else ""

        title_words = set(title.lower().split())
        relevant = bool(role_words & title_words) or not role_words

        req = re.search(r"Requirements:\s*([^.]+)\.", description)
        skills = [s.strip() for s in req.group(1).split(";")] if req else []

        sal = re.search(
            r"min=([\d.]+|None)\s+max=([\d.]+|None)\s+currency=(\S+)", block
        )
        salary_min = salary_max = None
        currency = None
        period = "unknown"
        stated = False
        if sal and sal.group(1) != "None":
            salary_min = float(sal.group(1))
            salary_max = float(sal.group(2)) if sal.group(2) != "None" else None
            currency = None if sal.group(3) in ("unknown", "None") else sal.group(3)
            stated = True
            period = "hour" if salary_min and salary_min < 2000 and currency in ("USD", "GBP", None) else "year"
            if currency == "INR" and salary_min and salary_min < 5000:
                period = "hour"

        mode = "unknown"
        low_desc = description.lower()
        if "remote" in low_desc:
            mode = "remote"
        elif "hybrid" in low_desc:
            mode = "hybrid"
        elif "on site" in low_desc or "on-site" in low_desc:
            mode = "onsite"

        seniority = "unknown"
        for word, level in (("senior", "senior"), ("junior", "junior"), ("lead", "lead"), ("associate", "junior")):
            if word in title.lower():
                seniority = level
                break

        facts.append(
            PostingFacts(
                posting_id=pid,
                is_relevant=relevant,
                relevance_note="" if relevant else "title does not match the requested role",
                normalised_title=title,
                seniority=seniority,
                work_mode=mode,
                skills=skills[:12],
                salary_is_stated=stated,
                salary_min=salary_min,
                salary_max=salary_max,
                salary_currency=currency,
                salary_period=period,
            )
        )
    return schema(facts=facts, notes=["Extracted by the offline stub model (regex), not an LLM."])

"""A deterministic, offline jobs provider.

Why this exists:

* Development and tests must not burn Adzuna quota or need network access.
* The committed sample runs must be **reproducible** -- cloning the repo and
  re-running should reproduce the same briefs, which a live API cannot
  guarantee.
* It lets me demonstrate the edge cases on demand: a niche role returns almost
  nothing, a broad role returns over 200 postings, and a configurable share of
  postings have missing or hourly pay.

Seeded from the query string, so the same search always returns the same data.
Set ``JOBS_PROVIDER=adzuna`` in ``.env`` to hit the real API instead.
"""

from __future__ import annotations

import hashlib
import random
from datetime import date, timedelta

from app.schemas import Posting

_COMPANIES = [
    "Northwind Analytics", "Bluepeak Software", "Crestline Staffing", "Hexford Labs",
    "Orbit Retail Group", "Sentinel Health Systems", "Volta Energy", "Marrow & Finch",
    "Kestrel Logistics", "Pinebrook Financial", "Aurora Robotics", "Quayside Media",
]

_SKILL_POOLS: dict[str, list[list[str]]] = {
    "data": [
        ["SQL", "Excel", "Power BI", "stakeholder management"],
        ["sql", "Python", "Tableau", "data cleaning"],
        ["Postgres", "Python", "dbt", "ETL"],
        ["PostgreSQL", "Looker", "statistics", "A/B testing"],
        ["Advanced Excel", "SQL", "dashboards", "reporting"],
    ],
    "software": [
        ["Java", "Spring Boot", "REST APIs", "Postgres"],
        ["JavaScript", "React", "Node", "CI/CD"],
        ["TypeScript", "React", "AWS", "Docker"],
        ["Python", "Django", "PostgreSQL", "Kubernetes"],
        ["js", "Next.js", "GraphQL", "k8s"],
    ],
    "civil": [
        ["AutoCAD", "structural analysis", "site supervision", "Revit"],
        ["AutoCAD", "STAAD Pro", "quantity surveying", "safety compliance"],
        ["Revit", "project scheduling", "concrete design", "MS Project"],
    ],
    "mechanical": [
        ["SolidWorks", "GD&T", "FEA", "manufacturing processes"],
        ["AutoCAD", "CATIA", "thermal analysis", "Six Sigma"],
        ["SolidWorks", "ANSYS", "tolerance analysis", "lean manufacturing"],
    ],
    "generic": [
        ["communication skills", "MS Office", "teamwork", "problem solving"],
        ["Excel", "documentation", "process improvement"],
    ],
}

_TITLE_PREFIXES = ["", "", "Senior ", "Junior ", "Lead ", "Associate "]
_SENIORITY_HINT = {"Senior ": "senior", "Junior ": "junior", "Lead ": "lead", "Associate ": "junior"}

# Annual salary floors by currency, used to make mock pay look plausible.
_SALARY_BASE = {"in": (600_000, "INR"), "us": (75_000, "USD"), "gb": (42_000, "GBP")}

# Roles with deliberately almost no supply, to exercise the broaden-and-retry path.
_NICHE_MARKERS = ("quantum", "cobol", "fortran", "mainframe", "llm evaluation", "tokamak")


def _pool_for(title: str) -> list[list[str]]:
    t = title.lower()
    if any(w in t for w in ("data", "analyst", "analytics", "bi ", "scientist")):
        return _SKILL_POOLS["data"]
    if any(w in t for w in ("software", "developer", "engineer - software", "backend", "frontend", "full stack")):
        return _SKILL_POOLS["software"]
    if "civil" in t:
        return _SKILL_POOLS["civil"]
    if "mechanical" in t:
        return _SKILL_POOLS["mechanical"]
    if t.strip() in ("engineer", "engineering"):
        # A bare "Engineer" returns a messy blend -- exactly the ambiguity the
        # clarifying pause is supposed to resolve.
        return _SKILL_POOLS["software"] + _SKILL_POOLS["civil"] + _SKILL_POOLS["mechanical"]
    return _SKILL_POOLS["generic"]


def _volume_for(title: str, requested: int) -> int:
    t = title.lower()
    if any(marker in t for marker in _NICHE_MARKERS):
        return min(requested, 3)
    if t.strip() in ("engineer", "engineering", "developer"):
        return requested  # very broad -> plenty
    return max(1, int(requested * 0.8))


def search(
    *,
    title: str,
    location: str,
    country_code: str = "in",
    days_old: int = 30,
    limit: int = 50,
) -> list[Posting]:
    """Return deterministic fake postings for one title/location query."""
    seed_src = f"{title}|{location}|{country_code}|{days_old}".lower()
    seed = int(hashlib.sha256(seed_src.encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)

    pool = _pool_for(title)
    count = _volume_for(title, limit)
    base_salary, currency = _SALARY_BASE.get(country_code, (50_000, "USD"))
    today = date.today()

    postings: list[Posting] = []
    for i in range(count):
        prefix = rng.choice(_TITLE_PREFIXES)
        full_title = f"{prefix}{title.strip().title()}"
        company = rng.choice(_COMPANIES)
        skills = list(rng.choice(pool))
        rng.shuffle(skills)
        created = today - timedelta(days=rng.randint(0, max(days_old - 1, 1)))

        # ~45% disclose pay. Of those, a slice quote an hourly rate instead of
        # an annual one, and a few omit the currency -- the messy-data cases.
        disclose = rng.random() < 0.45
        salary_min = salary_max = None
        salary_currency = None
        if disclose:
            bump = 1.0 + (0.35 if prefix in ("Senior ", "Lead ") else 0.0) - (0.2 if prefix == "Junior " else 0.0)
            centre = base_salary * bump * rng.uniform(0.85, 1.25)
            if rng.random() < 0.15:  # hourly quote
                centre = centre / 2080.0
            salary_min = round(centre * 0.9, 2)
            salary_max = round(centre * 1.15, 2)
            salary_currency = None if rng.random() < 0.1 else currency

        # A full advert body, not a snippet: the offline path should exercise the
        # same code as a complete description. A quarter of postings are emitted
        # as snippets on purpose, so the truncation handling is exercised too.
        mode = rng.choice(
            [
                "Hybrid working, three days on site.",
                "Fully remote within the country.",
                "On-site role at our main office.",
                "",
            ]
        )
        description = (
            f"{company} is hiring a {full_title} in {location}. "
            f"You will join a established team and work day to day with "
            f"{', '.join(skills[:3])}. "
            f"Requirements: {'; '.join(skills)}. "
            f"The successful candidate will own delivery end to end, partner with "
            f"stakeholders across the business, and help shape how we measure what we "
            f"build. We care more about judgement than years served. "
            + ("Competitive salary. " if not disclose else "")
            + f"{mode} "
            f"We review applications on a rolling basis and aim to reply within a week."
        )
        if rng.random() < 0.25:
            # As the real search endpoint returns it.
            description = description[:180].rstrip() + "\u2026"

        postings.append(
            Posting(
                id=f"mock-{seed}-{i}",
                title=full_title,
                company=company,
                location=location,
                description=description,
                url=f"https://example.invalid/jobs/mock-{seed}-{i}",
                created=created.isoformat(),
                salary_min=salary_min,
                salary_max=salary_max,
                salary_currency=salary_currency,
                salary_is_predicted=False,
                source="mock",
                matched_title_variant=title,
            )
        )
    return postings

"""Central configuration.

Everything tunable lives here so that no magic number is buried in a node.
Thresholds in particular are configuration, not code, because the assessment
asks us to *set and justify* them -- having them in one place makes them easy
to defend and easy to change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- models -----------------------------------------------------------
    llm_model: str = os.getenv("LLM_MODEL", "google_genai:gemini-2.0-flash")
    llm_fallback_model: str = os.getenv(
        "LLM_FALLBACK_MODEL", "google_genai:gemini-2.0-flash-lite"
    )
    llm_temperature: float = 0.0  # analysis must be as reproducible as possible

    # --- jobs data --------------------------------------------------------
    jobs_provider: str = os.getenv("JOBS_PROVIDER", "mock").lower()
    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "")
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "")
    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"
    adzuna_results_per_page: int = 50  # API maximum
    http_timeout_s: float = 20.0
    http_max_attempts: int = 4  # 1 try + 3 retries with backoff
    # Hard ceiling on jobs-API calls for one run. A niche role that returns
    # nothing can otherwise spend 30+ calls broadening into an empty market.
    max_tool_calls_per_run: int = 12

    # --- search / analysis volumes ----------------------------------------
    min_postings: int = _int("MIN_POSTINGS", 25)
    max_postings: int = _int("MAX_POSTINGS", 400)
    batch_size: int = _int("BATCH_SIZE", 40)
    max_broaden_retries: int = _int("MAX_BROADEN_RETRIES", 2)
    default_days_old: int = 30

    # --- persistence --------------------------------------------------------
    # Where paused runs are stored. Empty means in-process memory, which loses
    # a pause on restart -- fine for tests, wrong for anything deployed.
    checkpoint_db: str = os.getenv("CHECKPOINT_DB", "")

    # --- human-in-the-loop ------------------------------------------------
    enable_plan_approval: bool = os.getenv("ENABLE_PLAN_APPROVAL", "0") == "1"
    max_clarification_rounds: int = 1  # one pause; a vague answer is assumed, not re-asked

    # --- structured-output reliability ------------------------------------
    structured_output_attempts: int = 2  # per model, before falling back
    # Rate limits get their own budget: they are a scheduling problem, not a bad
    # response, so waiting them out must not consume a malformed-output attempt.
    rate_limit_max_waits: int = 4
    rate_limit_base_delay_s: float = 2.0

    # --- confidence thresholds -------------------------------------------
    # An insight is only as trustworthy as the number of postings behind it.
    # These are deliberately conservative: a CSM is going to repeat these
    # numbers to a paying client.
    confidence_high_min_support: int = 25
    confidence_high_min_share: float = 0.50  # of analysed, relevant postings
    confidence_medium_min_support: int = 10
    confidence_medium_min_share: float = 0.25
    # Pay insights need disclosure, not just volume.
    salary_high_min_disclosed: int = 20
    salary_high_min_disclosure_rate: float = 0.35
    salary_medium_min_disclosed: int = 8

    # --- hiring outlook scoring ------------------------------------------
    # See app/scoring.py for how these combine.
    outlook_thin_market_postings: int = 15
    outlook_deep_market_postings: int = 120
    outlook_concentrated_employer_share: float = 0.35

    # --- skill canonicalisation ------------------------------------------
    skill_alias_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {
            # canonical -> variants (all lower-cased, punctuation stripped)
            "PostgreSQL": ("postgres", "postgre sql", "psql", "postgresql"),
            "JavaScript": ("js", "java script", "ecmascript", "javascript"),
            "TypeScript": ("ts", "type script", "typescript"),
            "Microsoft Excel": ("excel", "ms excel", "advanced excel", "microsoft excel"),
            "Power BI": ("powerbi", "power bi", "microsoft power bi"),
            "Amazon Web Services": ("aws", "amazon web services", "amazon aws"),
            "Google Cloud Platform": ("gcp", "google cloud", "google cloud platform"),
            "Microsoft Azure": ("azure", "ms azure", "microsoft azure"),
            "CI/CD": ("cicd", "ci cd", "continuous integration", "ci/cd"),
            "Machine Learning": ("ml", "machine learning", "machinelearning"),
            "Natural Language Processing": ("nlp", "natural language processing"),
            "Node.js": ("node", "nodejs", "node js"),
            "scikit-learn": ("sklearn", "scikit learn", "scikitlearn"),
            "Kubernetes": ("k8s", "kube", "kubernetes"),
            "SQL": ("sql", "structured query language", "t sql", "tsql", "pl sql", "plsql"),
            "REST APIs": ("rest", "restful", "rest api", "rest apis", "restful apis"),
            "Communication": ("communication", "communication skills", "verbal communication"),
        }
    )


settings = Settings()

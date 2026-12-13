"""The jobs API exposed to the model as a LangChain tool.

The assessment requires "tool calling against a real jobs API, with the model
deciding how to use the tools". So:

* ``search_job_postings`` is a real ``@tool``, bound to the model in the fetch
  node, with a docstring written *for the model* -- it explains when to widen
  and what the arguments mean, because that docstring is the only instruction
  the model gets about this capability.
* The provider behind it is swappable (``adzuna`` or ``mock``) without the
  model knowing or caring.
* Rate limits, timeouts and HTTP errors are caught here and returned as a
  structured error payload rather than raised, so a failed call degrades the
  run instead of killing it. The model can then decide to try a different
  title or a wider radius.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from langchain_core.tools import tool

from app.config import settings
from app.credentials import SERVER, Credentials
from app.schemas import Posting
from app.tools import mock_provider

log = logging.getLogger(__name__)

# Calls made during the current process, surfaced in run notes and the demo.
# Module-global because the tool is called from several nodes; use
# ``calls_since`` rather than ``len(CALL_LOG)`` to report one run's spend.
CALL_LOG: list[dict[str, Any]] = []


def call_count() -> int:
    """Total jobs-API calls made so far in this process."""
    return len(CALL_LOG)


def calls_since(mark: int) -> list[dict[str, Any]]:
    """The calls made since ``mark``, which is a value from ``call_count()``."""
    return CALL_LOG[mark:]


class JobsAPIError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Adzuna
# ---------------------------------------------------------------------------


def _adzuna_search(
    *,
    title: str,
    location: str,
    country_code: str,
    days_old: int,
    limit: int,
    creds: Credentials = SERVER,
) -> list[Posting]:
    if not creds.app_id or not creds.app_key:
        raise JobsAPIError(
            "Adzuna credentials are missing. Set ADZUNA_APP_ID and ADZUNA_APP_KEY in .env, "
            "or set JOBS_PROVIDER=mock to run without a key."
        )

    collected: list[Posting] = []
    per_page = min(settings.adzuna_results_per_page, max(limit, 1))
    pages = max(1, -(-limit // per_page))  # ceil

    for page in range(1, pages + 1):
        url = f"{settings.adzuna_base_url}/{country_code}/search/{page}"
        params = {
            "app_id": creds.app_id,
            "app_key": creds.app_key,
            "what": title,
            "where": location,
            "max_days_old": days_old,
            "results_per_page": per_page,
            "content-type": "application/json",
        }
        payload = _get_with_retries(url, params)
        results = payload.get("results", []) or []
        for raw in results:
            collected.append(_to_posting(raw, title))
        if len(results) < per_page:
            break  # no more pages
        if len(collected) >= limit:
            break
    return collected[:limit]


def _get_with_retries(url: str, params: dict) -> dict:
    """GET with exponential backoff on 429/5xx/timeouts.

    Adzuna's free tier rate-limits aggressively, and a 429 half way through a
    multi-page fetch is normal rather than exceptional.
    """
    delay = 1.0
    last: Exception | None = None
    for attempt in range(1, settings.http_max_attempts + 1):
        try:
            with httpx.Client(timeout=settings.http_timeout_s) as client:
                response = client.get(url, params=params)
            if response.status_code == 429:
                raise JobsAPIError("rate limited (HTTP 429)")
            if response.status_code >= 500:
                raise JobsAPIError(f"upstream error (HTTP {response.status_code})")
            if response.status_code == 401:
                raise JobsAPIError("Adzuna rejected the credentials (HTTP 401)")
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.TransportError, JobsAPIError) as exc:
            last = exc
            if attempt == settings.http_max_attempts:
                break
            log.warning("jobs API attempt %s failed (%s); retrying in %.1fs", attempt, exc, delay)
            time.sleep(delay)
            delay *= 2
    raise JobsAPIError(f"jobs API unavailable after {settings.http_max_attempts} attempts: {last}")


def _to_posting(raw: dict, matched_variant: str) -> Posting:
    """Map Adzuna's response shape onto ours, tolerating missing fields."""
    company = ((raw.get("company") or {}).get("display_name") or "Unknown").strip()
    location = ((raw.get("location") or {}).get("display_name") or "").strip()
    return Posting(
        id=str(raw.get("id") or raw.get("redirect_url") or f"{company}:{raw.get('title')}"),
        title=(raw.get("title") or "").strip(),
        company=company,
        location=location,
        description=(raw.get("description") or "").strip(),
        url=raw.get("redirect_url") or "",
        created=raw.get("created"),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        # Adzuna returns annual figures in the country's currency and does not
        # name it, so we infer from the country in the fetch node.
        salary_currency=None,
        salary_is_predicted=bool(raw.get("salary_is_predicted") in (1, "1", True)),
        source="adzuna",
        matched_title_variant=matched_variant,
    )


# ---------------------------------------------------------------------------
# Provider dispatch
# ---------------------------------------------------------------------------


def fetch_postings(
    *,
    title: str,
    location: str,
    country_code: str = "in",
    days_old: int = 30,
    limit: int = 50,
    creds: Credentials | None = None,
) -> tuple[list[Posting], str | None]:
    """Run one search. Returns ``(postings, error_message)``.

    Never raises: the caller decides what a failure means.
    """
    creds = creds or SERVER
    started = time.time()
    provider = settings.jobs_provider
    error: str | None = None
    postings: list[Posting] = []
    try:
        if provider == "adzuna":
            postings = _adzuna_search(
                title=title,
                location=location,
                country_code=country_code,
                days_old=days_old,
                limit=limit,
                creds=creds,
            )
        else:
            postings = mock_provider.search(
                title=title,
                location=location,
                country_code=country_code,
                days_old=days_old,
                limit=limit,
            )
    except Exception as exc:  # noqa: BLE001 - surfaced to the agent, not swallowed
        error = str(exc)
        log.warning("fetch_postings failed for %r/%r: %s", title, location, exc)

    CALL_LOG.append(
        {
            "provider": provider,
            "title": title,
            "location": location,
            "country_code": country_code,
            "days_old": days_old,
            "limit": limit,
            "returned": len(postings),
            "error": error,
            "elapsed_s": round(time.time() - started, 2),
        }
    )
    return postings, error


# ---------------------------------------------------------------------------
# The LangChain tool the model sees
# ---------------------------------------------------------------------------


@tool("search_job_postings")
def search_job_postings(
    title: str,
    location: str,
    country_code: str = "in",
    days_old: int = 30,
    limit: int = 50,
) -> dict:
    """Search live job postings for one job title in one location.

    Call this once per job-title variant you want to cover. Running several
    narrow searches gives better coverage than one broad search, because each
    call matches the title text closely.

    Args:
        title: A job title employers actually advertise, e.g. "Data Analyst".
            Do not pass boolean strings or comma-separated lists; one title per call.
        location: A city, region or state, e.g. "Bangalore" or "Texas".
        country_code: Two-letter lower-case ISO country code, e.g. "in", "us", "gb".
        days_old: Only return postings newer than this many days. Widen this
            (up to 90) if a search returns too few postings.
        limit: Maximum postings to return for this call, up to 50.

    Returns:
        A dict with "count", a "postings" preview list, and "error" (null on
        success). If "error" is set the search failed -- try a different title
        or a wider days_old rather than repeating the identical call.
    """
    postings, error = fetch_postings(
        title=title,
        location=location,
        country_code=country_code,
        days_old=days_old,
        limit=min(limit, 50),
    )
    return {
        "count": len(postings),
        "error": error,
        # A compact preview only: the full posting bodies go into graph state
        # via fetch_postings, not back through the model's context window.
        "postings": [
            {"id": p.id, "title": p.title, "company": p.company, "location": p.location}
            for p in postings[:10]
        ],
    }


JOBS_TOOLS = [search_job_postings]

"""The Adzuna jobs API, exposed as a LangChain tool.

The model decides the arguments (title, location, pages, recency). The tool
never raises: rate limits (429), timeouts and 5xx are retried with backoff,
and anything that still fails comes back as a clean error message the model
can read, plus an `error` field we copy into the run notes.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from langchain_core.tools import tool

from scout.constants import (
    ADZUNA_BACKOFF_SECONDS,
    ADZUNA_BASE_URL,
    ADZUNA_MAX_ATTEMPTS,
    ADZUNA_MAX_PAGES_PER_CALL,
    ADZUNA_RESULTS_PER_PAGE,
    ADZUNA_TIMEOUT_SECONDS,
    COUNTRY_CURRENCY,
)

CACHE_DIR = Path(".cache/adzuna")
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class AdzunaError(Exception):
    pass


def _slim(job: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields we use, so state and checkpoints stay small."""
    return {
        "id": str(job.get("id", "")),
        "title": job.get("title", "") or "",
        "company": (job.get("company") or {}).get("display_name", "") or "",
        "location": (job.get("location") or {}).get("display_name", "") or "",
        "area": (job.get("location") or {}).get("area", []) or [],
        "description": job.get("description", "") or "",  # Adzuna gives a truncated snippet only
        "created": job.get("created", "") or "",
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        # "1" means Adzuna estimated the salary itself -> not disclosed pay
        "salary_is_predicted": str(job.get("salary_is_predicted", "0")),
        "contract_time": job.get("contract_time", "") or "",
        "category": (job.get("category") or {}).get("label", "") or "",
        "redirect_url": job.get("redirect_url", "") or "",
    }


def _cache_path(country: str, page: int, params: dict[str, Any]) -> Path:
    key = json.dumps({"c": country, "p": page, **{k: v for k, v in params.items() if k not in ("app_id", "app_key")}}, sort_keys=True)
    return CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest() + ".json")


def fetch_page(country: str, page: int, params: dict[str, Any], client: httpx.Client | None = None) -> dict[str, Any]:
    """GET one results page with retry + exponential backoff. Raises AdzunaError."""
    use_cache = os.getenv("SCOUT_CACHE", "0") == "1"
    cache_file = _cache_path(country, page, params)
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    url = f"{ADZUNA_BASE_URL}/{country}/search/{page}"
    own_client = client is None
    client = client or httpx.Client(timeout=ADZUNA_TIMEOUT_SECONDS)
    last_error = ""
    try:
        for attempt in range(ADZUNA_MAX_ATTEMPTS):
            try:
                response = client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"network error: {type(exc).__name__}"
            else:
                if response.status_code == 200:
                    data = response.json()
                    if use_cache:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(json.dumps(data), encoding="utf-8")
                    return data
                if response.status_code not in RETRYABLE_STATUS:
                    # 400/401/403/404: retrying will not help
                    raise AdzunaError(f"Adzuna returned HTTP {response.status_code}: {response.text[:200]}")
                last_error = f"HTTP {response.status_code}"
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdigit() and attempt < ADZUNA_MAX_ATTEMPTS - 1:
                    time.sleep(min(int(retry_after), 10))
                    continue
            if attempt < ADZUNA_MAX_ATTEMPTS - 1:
                time.sleep(ADZUNA_BACKOFF_SECONDS * (2**attempt))
        raise AdzunaError(f"Adzuna failed after {ADZUNA_MAX_ATTEMPTS} attempts ({last_error})")
    finally:
        if own_client:
            client.close()


def search_postings(
    what: str, where: str, country: str, max_days_old: int, pages: int, title_only: bool
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Plain-Python search used by the tool. Returns (postings, total_available, error)."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return [], 0, "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set in .env"
    country = (country or "").lower().strip()
    if country not in COUNTRY_CURRENCY:
        return [], 0, f"Unsupported country code '{country}'. Use one of: {', '.join(sorted(COUNTRY_CURRENCY))}"

    params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": ADZUNA_RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "sort_by": "date",
        "content-type": "application/json",
    }
    # title_only matches the words against the job title, which keeps results relevant
    params["title_only" if title_only else "what"] = what
    if where:
        params["where"] = where

    postings: list[dict[str, Any]] = []
    total = 0
    pages = max(1, min(int(pages), ADZUNA_MAX_PAGES_PER_CALL))
    for page in range(1, pages + 1):
        try:
            data = fetch_page(country, page, params)
        except AdzunaError as exc:
            # keep what earlier pages returned; report the error
            return postings, total, str(exc)
        total = int(data.get("count", 0) or 0)
        results = data.get("results", []) or []
        postings.extend(_slim(job) for job in results)
        if len(results) < ADZUNA_RESULTS_PER_PAGE or len(postings) >= total:
            break  # no more pages
    return postings, total, None


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    pages: int = 1,
    title_only: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Search live job postings on Adzuna.

    Args:
        what: Job title or keywords, e.g. "data analyst". One title variant per call.
        country: 2-letter country code: "in" (India), "us" (USA), "gb" (UK), ...
        where: City or state, e.g. "Bangalore" or "Texas". Empty string = whole country.
        max_days_old: Only postings from the last N days.
        pages: Pages of 50 results to fetch, 1-4. Use more pages for common roles.
        title_only: True = the words must appear in the job title (more relevant).
    """
    postings, total, error = search_postings(what, where, country, max_days_old, pages, title_only)
    if error and not postings:
        content = f"ERROR for '{what}' in '{where or country}': {error}. Try different arguments or stop."
    else:
        content = (
            f"Fetched {len(postings)} postings for '{what}' in '{where or country.upper()}' "
            f"(Adzuna reports {total} available)."
            + (f" Partial result, error: {error}" if error else "")
        )
    artifact = {"postings": postings, "error": error, "query": {"what": what, "where": where, "country": country}}
    return content, artifact

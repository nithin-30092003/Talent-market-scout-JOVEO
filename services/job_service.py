"""Adzuna jobs API client.

Pure HTTP + normalisation; no LLM here. Errors never raise into the graph:
every call returns a JobSearchResult with `postings` and an optional `error`.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import requests

from config.settings import settings

log = logging.getLogger(__name__)

# Adzuna serves one country per endpoint; currency is implied by the country.
COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
    "br": "BRL", "mx": "MXN", "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
    "ch": "CHF",
}
RESULTS_PER_PAGE = 50  # Adzuna maximum


@dataclass
class JobSearchResult:
    postings: list[dict] = field(default_factory=list)
    total_available: int = 0   # Adzuna's own count of matches (may exceed what we fetch)
    pages_fetched: int = 0
    error: str | None = None


def normalise_posting(raw: dict, country: str) -> dict:
    """Map an Adzuna result onto our flat posting shape. Missing fields stay None."""
    company = (raw.get("company") or {}).get("display_name")
    location = raw.get("location") or {}
    predicted = str(raw.get("salary_is_predicted", "0")) == "1"
    return {
        "id": str(raw.get("id")) if raw.get("id") is not None else None,
        "title": (raw.get("title") or "").strip() or None,
        "employer": company,
        "location": location.get("display_name"),
        "location_area": location.get("area") or [],
        "description": raw.get("description") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna fills in *estimated* salaries for some ads; we must not count those as disclosed pay.
        "salary_is_predicted": predicted,
        "salary_currency": COUNTRY_CURRENCY.get(country),
        "created": raw.get("created"),
        # Drop tracking params: Adzuna appends utm_source=<app_id>, which must not end up in shared briefs.
        "url": (raw.get("redirect_url") or "").split("?")[0] or None,
        "contract_type": raw.get("contract_type"),
        "contract_time": raw.get("contract_time"),
        "category": (raw.get("category") or {}).get("label"),
        "country": country,
    }


def _get_page(country: str, page: int, params: dict) -> dict:
    """One HTTP call with exponential backoff on 429 / 5xx / timeouts."""
    url = f"{settings.adzuna_base_url}/{country}/search/{page}"
    last_err = None
    for attempt in range(settings.http_max_retries):
        try:
            resp = requests.get(url, params=params, timeout=settings.http_timeout_s)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.Timeout:
            last_err = "timeout"
            time.sleep(2 ** attempt)
        except requests.RequestException as exc:  # 4xx other than 429: don't retry
            raise RuntimeError(f"Adzuna request failed: {exc}") from exc
    raise RuntimeError(f"Adzuna unavailable after {settings.http_max_retries} attempts ({last_err})")


def search_jobs(
    what: str,
    country: str,
    where: str | None = None,
    max_days_old: int | None = 30,
    max_results: int = 100,
) -> JobSearchResult:
    """Fetch up to `max_results` postings across pages for one query."""
    country = country.lower()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return JobSearchResult(error="Adzuna credentials missing (ADZUNA_APP_ID / ADZUNA_APP_KEY)")
    if country not in COUNTRY_CURRENCY:
        return JobSearchResult(error=f"Country '{country}' not supported by Adzuna")

    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what,
        "results_per_page": RESULTS_PER_PAGE,
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    if max_days_old:
        params["max_days_old"] = max_days_old

    result = JobSearchResult()
    pages_needed = max(1, -(-max_results // RESULTS_PER_PAGE))
    for page in range(1, pages_needed + 1):
        try:
            data = _get_page(country, page, params)
        except RuntimeError as exc:
            log.warning("search_jobs(%s, %s) page %d: %s", what, where, page, exc)
            result.error = str(exc)
            break  # keep whatever earlier pages returned
        result.pages_fetched += 1
        result.total_available = data.get("count", 0)
        batch = data.get("results", [])
        result.postings.extend(normalise_posting(r, country) for r in batch)
        if len(batch) < RESULTS_PER_PAGE or len(result.postings) >= max_results:
            break
    result.postings = result.postings[:max_results]
    return result

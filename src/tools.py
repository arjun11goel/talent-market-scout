# The jobs API (Adzuna) exposed as a LangChain tool.
# The model decides HOW to call it (which titles, how many pages); this file does the HTTP work
# and turns messy API data into clean posting dicts. It never raises: errors come back as data.

import os
import time
import requests
from langchain_core.tools import tool

from src.config import COUNTRY_CURRENCY

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50   # Adzuna maximum
TIMEOUT_SECONDS = 15


def clean_posting(raw, query_title):
    """Keep only the fields we need, with safe defaults for missing data."""
    company = (raw.get("company") or {}).get("display_name") or "Unknown"
    location = (raw.get("location") or {}).get("display_name") or ""
    description = (raw.get("description") or "").replace("\n", " ").strip()
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": company.strip(),
        "location": location.strip(),
        "created": raw.get("created") or "",
        "description": description[:400],          # Adzuna only gives a snippet anyway
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # "1" means Adzuna ESTIMATED the salary -> the employer did not disclose it
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_time": raw.get("contract_time") or "",
        "url": raw.get("redirect_url") or "",
        "query_title": query_title,
    }


def get_page(country, page, params):
    """One HTTP call with simple retry for rate limits (429), server errors and timeouts."""
    url = ADZUNA_URL.format(country=country, page=page)
    last_error = ""
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=TIMEOUT_SECONDS)
            if response.status_code == 200:
                return response.json(), ""
            if response.status_code in (429, 500, 502, 503):
                last_error = f"HTTP {response.status_code}"
                time.sleep(2 * (attempt + 1))      # wait 2s, 4s, 6s
                continue
            # 400 / 401 / 403 etc: retrying will not help
            return None, f"HTTP {response.status_code}: {response.text[:150]}"
        except requests.exceptions.Timeout:
            last_error = "timeout"
            time.sleep(2 * (attempt + 1))
        except requests.exceptions.RequestException as error:
            last_error = f"network error: {error}"
            time.sleep(2 * (attempt + 1))
    return None, last_error


@tool
def search_jobs(title: str, location: str, country_code: str, max_days_old: int = 30,
                pages: int = 1, search_in: str = "title") -> dict:
    """Search live job postings on the Adzuna jobs API.

    Args:
        title: one job title to search for, e.g. "Data Analyst".
        location: city or region, e.g. "Bangalore" or "Texas". Use "" for the whole country.
        country_code: two-letter lowercase country code, e.g. "in", "us", "gb".
        max_days_old: only return postings from the last N days (7-90).
        pages: how many pages of 50 results to fetch (1-3). More pages = more postings.
        search_in: "title" to match the job title only (precise) or "anywhere" (broader).
    """
    country_code = (country_code or "").lower().strip()
    if country_code not in COUNTRY_CURRENCY:
        return {"ok": False, "postings": [], "total_count": 0,
                "error": f"country '{country_code}' is not supported by Adzuna"}

    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"ok": False, "postings": [], "total_count": 0,
                "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY missing in .env"}

    pages = max(1, min(int(pages or 1), 3))
    max_days_old = max(7, min(int(max_days_old or 30), 90))

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if search_in == "anywhere":
        params["what"] = title
    else:
        params["title_only"] = title
    if location:
        params["where"] = location

    postings = []
    total_count = 0
    errors = []
    for page in range(1, pages + 1):
        data, error = get_page(country_code, page, params)
        if error:
            errors.append(f"page {page}: {error}")
            break
        total_count = max(total_count, int(data.get("count") or 0))
        results = data.get("results") or []
        postings.extend(clean_posting(r, title) for r in results)
        if len(results) < RESULTS_PER_PAGE:   # no more pages
            break
        time.sleep(0.5)                       # be polite to the free API

    return {
        "ok": len(errors) == 0 or len(postings) > 0,
        "postings": postings,
        "total_count": total_count,
        "error": "; ".join(errors),
    }

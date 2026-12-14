# The jobs tool must never crash: bad keys, timeouts, rate limits and bad countries come back as data.

from src import tools
from tests.fakes import FakeResponse


def setup(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test")
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)


def test_unsupported_country(monkeypatch):
    setup(monkeypatch)
    result = tools.search_jobs.invoke({"title": "Data Analyst", "location": "Lagos", "country_code": "ng"})
    assert result["ok"] is False and "not supported" in result["error"]


def test_missing_keys(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    result = tools.search_jobs.invoke({"title": "Data Analyst", "location": "", "country_code": "in"})
    assert result["ok"] is False and "missing" in result["error"]


def test_rate_limit_is_retried_then_reported(monkeypatch):
    setup(monkeypatch)
    calls = []

    def always_429(url, params=None, timeout=None):
        calls.append(1)
        return FakeResponse(429, {})
    monkeypatch.setattr(tools.requests, "get", always_429)
    result = tools.search_jobs.invoke({"title": "Data Analyst", "location": "", "country_code": "in"})
    assert len(calls) == 3                       # retried 3 times
    assert result["postings"] == [] and "429" in result["error"]


def test_bad_key_is_not_retried(monkeypatch):
    setup(monkeypatch)
    calls = []

    def unauthorized(url, params=None, timeout=None):
        calls.append(1)
        return FakeResponse(401, {"display": "bad key"})
    monkeypatch.setattr(tools.requests, "get", unauthorized)
    result = tools.search_jobs.invoke({"title": "Data Analyst", "location": "", "country_code": "in"})
    assert len(calls) == 1 and "401" in result["error"]


def test_clean_posting_handles_missing_fields():
    p = tools.clean_posting({"id": 5}, "Data Analyst")
    assert p["company"] == "Unknown" and p["salary_min"] is None and p["salary_is_predicted"] is False

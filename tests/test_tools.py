"""Adzuna client and the @tool wrapper, with HTTP mocked."""
import requests

from services import job_service
from tools.adzuna_tool import search_job_postings


class _Resp:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


RAW = {"id": 42, "title": " Data Analyst ", "company": {"display_name": "Acme"},
       "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
       "description": "SQL", "salary_min": 600000, "salary_max": 900000, "salary_is_predicted": "1",
       "created": "2026-12-01T00:00:00Z", "redirect_url": "https://adzuna/x"}


def _creds(monkeypatch):
    monkeypatch.setattr(job_service, "settings", type(job_service.settings)(adzuna_app_id="id", adzuna_app_key="k"))
    monkeypatch.setattr(job_service.time, "sleep", lambda s: None)


def test_normalise_posting_marks_predicted_salary():
    p = job_service.normalise_posting(RAW, "in")
    assert p["id"] == "42" and p["title"] == "Data Analyst" and p["employer"] == "Acme"
    assert p["salary_is_predicted"] is True and p["salary_currency"] == "INR"


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    _creds(monkeypatch)
    responses = iter([_Resp(429), _Resp(200, {"count": 1, "results": [RAW]})])
    monkeypatch.setattr(job_service.requests, "get", lambda *a, **k: next(responses))
    res = job_service.search_jobs("data analyst", "in", "Bangalore")
    assert res.error is None and len(res.postings) == 1


def test_timeouts_return_error_not_exception(monkeypatch):
    _creds(monkeypatch)

    def boom(*a, **k):
        raise requests.Timeout()
    monkeypatch.setattr(job_service.requests, "get", boom)
    res = job_service.search_jobs("data analyst", "in")
    assert res.postings == [] and "timeout" in res.error


def test_pagination_stops_at_max_results(monkeypatch):
    _creds(monkeypatch)
    pages = []

    def get(url, params, timeout):
        pages.append(url)
        return _Resp(200, {"count": 500, "results": [dict(RAW, id=i) for i in range(50)]})
    monkeypatch.setattr(job_service.requests, "get", get)
    res = job_service.search_jobs("x", "gb", max_results=100)
    assert len(pages) == 2 and len(res.postings) == 100


def test_missing_credentials_and_bad_country(monkeypatch):
    monkeypatch.setattr(job_service, "settings", type(job_service.settings)(adzuna_app_id="", adzuna_app_key=""))
    assert "credentials" in job_service.search_jobs("x", "in").error
    _creds(monkeypatch)
    assert "not supported" in job_service.search_jobs("x", "ae").error


def test_tool_is_a_langchain_tool_returning_artifact(monkeypatch):
    monkeypatch.setattr("tools.adzuna_tool.search_jobs",
                        lambda **kw: job_service.JobSearchResult(postings=[{"id": "1"}], total_available=7))
    msg = search_job_postings.invoke({"type": "tool_call", "id": "t1", "name": "search_job_postings",
                                      "args": {"what": "data analyst", "country": "in"}})
    assert "fetched 1 of 7" in msg.content
    assert msg.artifact["postings"] == [{"id": "1"}]

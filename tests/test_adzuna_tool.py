import httpx
import respx

from scout.tools.adzuna import search_jobs, search_postings
from tests.conftest import make_job

URL = r"https://api\.adzuna\.com/v1/api/jobs/.*"


def ok(n=3, total=3):
    return httpx.Response(200, json={"count": total, "results": [make_job(i) for i in range(n)]})


@respx.mock
def test_429_then_success_is_retried():
    route = respx.get(url__regex=URL).mock(side_effect=[httpx.Response(429), ok()])
    postings, total, error = search_postings("data analyst", "Bangalore", "in", 30, 1, True)
    assert error is None and len(postings) == 3 and route.call_count == 2
    assert postings[0]["salary_is_predicted"] == "0" and postings[0]["company"]


@respx.mock
def test_timeouts_and_5xx_return_clean_error_not_exception():
    route = respx.get(url__regex=URL).mock(side_effect=[httpx.ReadTimeout("slow"), httpx.Response(503), httpx.Response(502)])
    postings, total, error = search_postings("data analyst", "", "in", 30, 1, True)
    assert postings == [] and "after 3 attempts" in error and route.call_count == 3


@respx.mock
def test_401_is_not_retried():
    route = respx.get(url__regex=URL).mock(return_value=httpx.Response(401, text="bad key"))
    _, _, error = search_postings("x", "", "us", 30, 1, True)
    assert "401" in error and route.call_count == 1


@respx.mock
def test_tool_returns_message_and_artifact_on_error():
    respx.get(url__regex=URL).mock(return_value=httpx.Response(500))
    msg = search_jobs.invoke({"type": "tool_call", "id": "1", "name": "search_jobs", "args": {"what": "x", "country": "in"}})
    assert msg.content.startswith("ERROR")
    assert msg.artifact["postings"] == [] and msg.artifact["error"]


def test_bad_country_and_missing_keys(monkeypatch):
    assert "Unsupported country" in search_postings("x", "", "zz", 30, 1, True)[2]
    monkeypatch.delenv("ADZUNA_APP_KEY")
    assert "not set" in search_postings("x", "", "in", 30, 1, True)[2]


@respx.mock
def test_pagination_stops_when_results_run_out():
    route = respx.get(url__regex=URL).mock(side_effect=[ok(50, 70), ok(20, 70)])
    postings, total, error = search_postings("x", "", "in", 30, 4, True)
    assert len(postings) == 70 and total == 70 and route.call_count == 2
    sent = route.calls[0].request.url.params
    assert sent["results_per_page"] == "50" and sent["title_only"] == "x" and sent["max_days_old"] == "30"

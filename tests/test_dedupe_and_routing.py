from scout.constants import ENOUGH_POSTINGS, MAX_BROADEN_RETRIES, MAX_CLARIFY_ROUNDS
from scout.models import ClarityCheck, ParsedRequest
from scout.nodes.search import classify_titles, dedupe, route_enough_postings
from scout.nodes.understand import route_clarity


def job(i, title="Data Analyst", company="Acme", location="Bangalore"):
    return {"id": str(i), "title": title, "company": company, "location": location}


# ---------------------------------------------------------------- dedupe
def test_dedupe_by_id_and_by_normalised_key():
    existing = [job(1)]
    new = [job(1), job(2, title="DATA ANALYST", company="acme.", location="bangalore"), job(3, company="Other"), job(3, company="Other")]
    out = dedupe(existing, new)
    assert [p["id"] for p in out] == ["3"]   # 1 = same id, 2 = same title+company+location


def test_title_classification():
    postings = [job(1, "Senior Data Analyst"), job(2, "Data Engineer"), job(3, "Chef"), job(4, "Analyst, Data & Insights")]
    relevant, borderline, irrelevant = classify_titles(postings, ["Data Analyst"])
    assert [p["id"] for p in relevant] == ["1", "4"]
    assert [p["id"] for p in borderline] == ["2"]
    assert [p["id"] for p in irrelevant] == ["3"]


# ---------------------------------------------------------------- routing decision 1
def _clarity(is_clear):
    return ClarityCheck(is_clear=is_clear, questions=[] if is_clear else ["Which city?"], parsed=ParsedRequest(role="Engineer"))


def test_route_clear_skips_pause():
    assert route_clarity({"clarity": _clarity(True), "clarify_rounds": 0}) == "clear"


def test_route_unclear_asks():
    assert route_clarity({"clarity": _clarity(False), "clarify_rounds": 0}) == "unclear"


def test_route_unclear_stops_asking_after_cap():
    assert route_clarity({"clarity": _clarity(False), "clarify_rounds": MAX_CLARIFY_ROUNDS}) == "clear"


# ---------------------------------------------------------------- routing decision 2
def test_route_enough_postings():
    assert route_enough_postings({"postings": [job(i) for i in range(ENOUGH_POSTINGS)], "fetch_retries": 0}) == "enough"


def test_route_too_few_broadens():
    assert route_enough_postings({"postings": [job(1)], "fetch_retries": 0}) == "too_few"
    assert route_enough_postings({"postings": [job(1)], "fetch_retries": MAX_BROADEN_RETRIES - 1}) == "too_few"


def test_retry_cap_stops_at_two():
    assert MAX_BROADEN_RETRIES == 2
    assert route_enough_postings({"postings": [], "fetch_retries": 2}) == "enough"


def test_title_abbreviations_match():
    postings = [job(1, "SDE II"), job(2, "Sr. Software Engineers"), job(3, "Civil Engineer")]
    relevant, borderline, irrelevant = classify_titles(postings, ["Software Engineer"])
    assert [p["id"] for p in relevant] == ["1", "2"]
    assert [p["id"] for p in borderline] == ["3"]

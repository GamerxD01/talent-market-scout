"""Shared fakes: no real network and no real LLM in tests.

- Adzuna is mocked with respx (the real httpx code in tools/adzuna.py runs).
- The LLM is replaced through scout.llm.set_overrides with small deterministic fakes.
"""

from __future__ import annotations

import re
import zlib
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import AIMessage, ToolMessage

from scout import llm
from scout.models import (
    BriefDraft,
    BroadenSuggestion,
    ClarityCheck,
    InsightText,
    ParsedRequest,
    PostingSkills,
    RelevanceBatch,
    RelevanceVerdict,
    SearchPlan,
    SkillExtraction,
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setenv("SCOUT_CACHE", "0")
    monkeypatch.setattr("scout.tools.adzuna.ADZUNA_BACKOFF_SECONDS", 0)  # no real sleeping
    yield
    llm.set_overrides(None, None)


# ---------------------------------------------------------------- fake Adzuna data
def make_job(i: int, title: str = "Data Analyst", company: str | None = None, days_old: int = 3,
             salary: tuple[float, float] | None = (600000, 900000), predicted: str = "0", location: str = "Bangalore") -> dict[str, Any]:
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "id": str(1000 + i),
        # vary title / company / location so the same job is not deduped as a repost
        "title": ["", "Senior ", "Junior ", "Lead "][i % 4] + title,
        "company": {"display_name": company or f"Company {i % 45}"},
        "location": {"display_name": f"{location} Zone {i // 45}", "area": ["India", location]},
        "description": "We need SQL, Python, Power BI and Excel. Postgres a plus.",
        "created": created,
        "salary_min": salary[0] if salary else None,
        "salary_max": salary[1] if salary else None,
        "salary_is_predicted": predicted,
        "category": {"label": "IT Jobs"},
    }


class FakeAdzuna:
    """respx side effect. `total` jobs exist for any query; set total=0 for niche roles."""

    def __init__(self, total: int = 120, title: str = "Data Analyst"):
        self.total = total
        self.title = title
        self.calls: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.calls.append(params)
        page = int(request.url.path.rstrip("/").split("/")[-1])
        per_page = int(params.get("results_per_page", 50))
        start = (page - 1) * per_page
        # offset by query text so different title variants return different ids
        offset = (zlib.crc32((params.get("title_only") or params.get("what") or "").encode()) % 97) * 10_000
        jobs = [make_job(offset + i, title=self.title) for i in range(start, min(start + per_page, self.total))]
        return httpx.Response(200, json={"count": self.total, "results": jobs})


@pytest.fixture
def adzuna():
    fake = FakeAdzuna()
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url__regex=r"https://api\.adzuna\.com/v1/api/jobs/.*").mock(side_effect=fake)
        yield fake


# ---------------------------------------------------------------- fake LLM
def _text(messages) -> str:
    return "\n".join(str(getattr(m, "content", m)) for m in messages)


class FakeLLM:
    """Deterministic stand-in for the structured-output calls."""

    def __init__(self, vague_answers: bool = False):
        self.vague_answers = vague_answers
        self.calls: list[str] = []

    def __call__(self, schema, messages):
        self.calls.append(schema.__name__)
        text = _text(messages)
        if schema is ClarityCheck:
            if "Engineer, Texas" in text:
                answered = "User answered" in text and not self.vague_answers
                if not answered:
                    return ClarityCheck(
                        is_clear=False,
                        ambiguities=["engineer type", "which part of Texas"],
                        questions=["Which kind of engineer? (software, civil, mechanical)", "Which city in Texas? (Austin, Houston, Dallas, or the whole state)"],
                        parsed=ParsedRequest(role="Engineer", location="Texas", country_code="us"),
                        fallback_assumptions=["Assuming software engineer, the most common meaning.", "Assuming the whole state of Texas."],
                    )
                return ClarityCheck(is_clear=True, parsed=ParsedRequest(role="Software Engineer", location="Austin, Texas", country_code="us", currency="USD"))
            role, _, loc = re.search(r"Hiring request: '([^']*)'", text).group(1).partition(",")
            return ClarityCheck(is_clear=True, parsed=ParsedRequest(role=role.strip(), location=loc.strip(), country_code="in"))
        if schema is SearchPlan:
            if "Software Engineer" in text:
                return SearchPlan(title_variants=["Software Engineer", "Software Developer"], country="us", where="Austin, Texas", currency="USD")
            role = re.search(r'"role": "([^"]*)"', text).group(1)
            return SearchPlan(title_variants=[role], country="in", where="Bangalore", currency="INR")
        if schema is SkillExtraction:
            ids = re.findall(r"posting_id: (\S+)", text)
            # deliberately messy spellings: normalisation must merge them
            return SkillExtraction(items=[PostingSkills(posting_id=i, skills=["SQL", "Postgres", "postgresql", "PowerBI", "Power BI"]) for i in ids])
        if schema is RelevanceBatch:
            ids = re.findall(r"^(\S+): ", text, re.M)
            return RelevanceBatch(verdicts=[RelevanceVerdict(posting_id=i, relevant=False) for i in ids])
        if schema is BroadenSuggestion:
            return BroadenSuggestion(extra_title_variants=["Analytics Associate"], wider_where="Karnataka")
        if schema is BriefDraft:
            ids = re.findall(r'"fact_id": "([^"]+)"', text)
            return BriefDraft(
                summary="Demand is healthy and recent.",
                insights=[InsightText(fact_id=i, text="A sentence with an invented number 9999.") if i == "pay" else InsightText(fact_id=i, text=f"Plain sentence about {i}.") for i in ids],
                recommended_title="Data Analyst",
                outlook_reason="Many recent postings from many employers.",
            )
        raise AssertionError(f"unexpected schema {schema}")


class FakeToolModel:
    """Stand-in for model.bind_tools([search_jobs]): first turn asks for one search
    per title variant, second turn stops."""

    def __init__(self, tools):
        self.tools = tools

    def invoke(self, messages):
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage(content="Done.")
        plan_text = _text(messages)
        titles = re.findall(r'"title_variants": \[([^\]]*)\]', plan_text.replace("\n", ""))
        variants = re.findall(r'"([^"]+)"', titles[-1]) if titles else ["Data Analyst"]
        country = re.search(r'"country": "(\w+)"', plan_text).group(1)
        where = re.search(r'"where": "([^"]*)"', plan_text).group(1)
        return AIMessage(
            content="",
            tool_calls=[
                {"name": "search_jobs", "args": {"what": v, "country": country, "where": where, "pages": 2}, "id": f"call_{i}", "type": "tool_call"}
                for i, v in enumerate(variants)
            ],
        )


@pytest.fixture
def fake_llm():
    fake = FakeLLM()
    llm.set_overrides(structured=fake, tool_model=FakeToolModel)
    return fake

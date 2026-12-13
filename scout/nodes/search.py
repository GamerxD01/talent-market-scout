"""plan_search -> approve_plan -> fetch_agent <-> tools -> dedupe_filter -> (broaden -> fetch_agent)*"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import interrupt
from pydantic import ValidationError

from scout import llm
from scout.constants import (
    COUNTRY_CURRENCY,
    ENOUGH_POSTINGS,
    MAX_BROADEN_RETRIES,
    MAX_TOOL_CALLS_PER_ROUND,
)
from scout.models import BroadenSuggestion, RelevanceBatch, SearchPlan
from scout.prompts import BROADEN_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM, RELEVANCE_SYSTEM
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs


# ------------------------------------------------------------------ plan
def _fix_plan(plan: SearchPlan, state: ScoutState) -> tuple[SearchPlan, list[str]]:
    """Make the plan safe to execute whatever the LLM said."""
    warnings: list[str] = []
    country = (plan.country or "").lower().strip()
    if country not in COUNTRY_CURRENCY:
        fallback = (state["parsed"].country_code or (state.get("preferences") or {}).get("country") or "in").lower()
        warnings.append(f"Planner gave unsupported country '{plan.country}'; using '{fallback}'.")
        country = fallback if fallback in COUNTRY_CURRENCY else "in"
    variants: list[str] = []
    for title in plan.title_variants:
        title = " ".join(title.split())
        if title and title.lower() not in {v.lower() for v in variants}:
            variants.append(title)
    # Adzuna reports pay in the local currency, so the currency follows the country.
    return plan.model_copy(update={"country": country, "currency": COUNTRY_CURRENCY[country], "title_variants": variants[:5] or [state["parsed"].role]}), warnings


def plan_search(state: ScoutState) -> dict[str, Any]:
    """LLM turns the parsed request into a SearchPlan (structured output)."""
    parsed = state["parsed"]
    context = {
        "request": state["raw_request"],
        "parsed": parsed.model_dump(),
        "clarifications": state.get("qa_log", []),
        "assumptions": state.get("assumptions", []),
        "preferences": state.get("preferences", {}),
    }
    warnings: list[str] = []
    try:
        plan = llm.structured(SearchPlan, [SystemMessage(PLAN_SYSTEM), HumanMessage(json.dumps(context, indent=1))])
    except Exception as exc:
        warnings.append(f"Search planner failed ({type(exc).__name__}); used the request as the search.")
        country = parsed.country_code or (state.get("preferences") or {}).get("country") or "in"
        plan = SearchPlan(
            title_variants=[parsed.role or state["raw_request"]],
            country=country,
            where=parsed.location,
            currency=COUNTRY_CURRENCY.get(country, "INR"),
        )
    plan, fix_warnings = _fix_plan(plan, state)
    return {"search_plan": plan, "warnings": warnings + fix_warnings}


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Optional second pause: the user approves or edits the plan before any API calls.
    Skipped entirely when auto_approve is set (--auto-approve)."""
    if state.get("auto_approve"):
        return {}
    plan = state["search_plan"]
    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    edits = decision.get("edits") if isinstance(decision, dict) else None
    if not edits:
        return {}
    try:
        updated = SearchPlan.model_validate({**plan.model_dump(), **edits})
    except ValidationError as exc:
        return {"warnings": [f"Plan edits ignored, they were invalid: {exc.errors()[0]['msg']}"]}
    updated, warnings = _fix_plan(updated, state)
    return {"search_plan": updated, "assumptions": state.get("assumptions", []) + [f"User edited the search plan: {edits}"], "warnings": warnings}


# ------------------------------------------------------------------ fetch (tool calling)
def _kickoff(state: ScoutState) -> str:
    plan = state["search_plan"]
    have = len(state.get("postings", []))
    text = f"Search plan:\n{plan.model_dump_json(indent=1)}\n"
    if state.get("fetch_retries", 0):
        text += (
            f"\nThis is broaden round {state['fetch_retries']}: earlier rounds found only {have} relevant postings. "
            "Search every title variant again with this wider plan.\n"
        )
    return text + f"Collect about {plan.target_postings} postings in total."


def _default_tool_calls(state: ScoutState) -> AIMessage:
    """If the model fails or refuses to call the tool, we still run the plan."""
    plan = state["search_plan"]
    calls = [
        {
            "name": "search_jobs",
            "args": {"what": title, "country": plan.country, "where": plan.where, "max_days_old": plan.max_days_old, "pages": 2 if i == 0 else 1},
            "id": f"default_{state.get('fetch_retries', 0)}_{i}",
            "type": "tool_call",
        }
        for i, title in enumerate(plan.title_variants[:MAX_TOOL_CALLS_PER_ROUND])
    ]
    return AIMessage(content="Running the search plan directly.", tool_calls=calls)


def fetch_agent(state: ScoutState) -> dict[str, Any]:
    """The model, with search_jobs bound via bind_tools, decides which searches to run.
    ToolNode executes them and we loop back here until the model stops or the cap is hit."""
    used = state.get("tool_calls_used", 0)
    if used >= MAX_TOOL_CALLS_PER_ROUND:
        return {"warnings": [f"Tool-call cap reached ({MAX_TOOL_CALLS_PER_ROUND}) in fetch round {state.get('fetch_retries', 0)}."]}

    history = state.get("messages", [])
    new = [] if history else [HumanMessage(_kickoff(state))]
    warnings: list[str] = []
    try:
        response = llm.tool_model([search_jobs]).invoke([SystemMessage(FETCH_SYSTEM), *history, *new])
    except Exception as exc:
        warnings.append(f"Fetch model failed ({type(exc).__name__}); ran the search plan directly.")
        response = _default_tool_calls(state) if not history else AIMessage(content="Stopping after model error.")

    if not history and not getattr(response, "tool_calls", None):
        warnings.append("Fetch model made no tool calls; ran the search plan directly.")
        response = _default_tool_calls(state)

    calls = list(getattr(response, "tool_calls", None) or [])
    remaining = MAX_TOOL_CALLS_PER_ROUND - used
    if len(calls) > remaining:
        # Rebuild the message with only the calls we allow. The cap is then reached,
        # so this message is never sent back to the model.
        response = AIMessage(content="", tool_calls=calls[:remaining], id=response.id)
        warnings.append(f"Model asked for {len(calls)} searches; capped at {remaining}.")
        calls = calls[:remaining]
    return {"messages": new + [response], "tool_calls_used": used + len(calls), "warnings": warnings}


def route_after_fetch_agent(state: ScoutState) -> Literal["tools", "dedupe_filter"]:
    """Tool loop: run the tool calls the model asked for, otherwise move on."""
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "dedupe_filter"


# ------------------------------------------------------------------ dedupe + relevance
_STOP = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "i", "ii", "iii", "iv",
         "the", "of", "and", "for", "in", "at", "a", "an", "to", "with", "trainee", "intern", "fresher", "level", "entry", "mid"}


# Common title abbreviations, expanded so "SDE II" matches "Software Engineer"
# and "Sr. BI Analyst" matches "Business Intelligence Analyst".
_ABBREVIATIONS = {
    "sde": {"software", "development", "engineer"}, "swe": {"software", "engineer"},
    "sre": {"site", "reliability", "engineer"}, "qa": {"quality", "assurance"},
    "bi": {"business", "intelligence"}, "ml": {"machine", "learning"}, "ai": {"artificial", "intelligence"},
    "pm": {"product", "manager"}, "ux": {"user", "experience"}, "ui": {"user", "interface"},
    "hr": {"human", "resources"}, "devops": {"devops", "engineer"}, "dev": {"developer"},
    "eng": {"engineer"}, "engg": {"engineer"}, "mgr": {"manager"},
}
_PLURALS = {"engineers": "engineer", "developers": "developer", "analysts": "analyst", "managers": "manager"}


def title_tokens(title: str) -> set[str]:
    tokens: set[str] = set()
    for t in re.findall(r"[a-z0-9+#]+", (title or "").lower()):
        if t in _STOP:
            continue
        t = _PLURALS.get(t, t)
        tokens |= _ABBREVIATIONS.get(t, {t})
    return tokens


def norm_key(posting: dict[str, Any]) -> str:
    """Same job posted twice (different Adzuna ids) -> same key."""
    def clean(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", (s or "").lower())
    return f"{clean(posting.get('title', ''))}|{clean(posting.get('company', ''))}|{clean(posting.get('location', ''))}"


def dedupe(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """New postings not already present by Adzuna id or by normalised title+company+location."""
    seen_ids = {p["id"] for p in existing}
    seen_keys = {norm_key(p) for p in existing}
    out: list[dict[str, Any]] = []
    for p in new:
        key = norm_key(p)
        if not p.get("id") or p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        out.append(p)
    return out


def classify_titles(postings: list[dict[str, Any]], variants: list[str]) -> tuple[list, list, list]:
    """Cheap title match first. Returns (relevant, borderline, irrelevant).
    relevant   = every core word of some title variant is in the posting title
    borderline = shares at least one core word (LLM decides)
    irrelevant = shares nothing"""
    variant_sets = [title_tokens(v) for v in variants if title_tokens(v)]
    core_words = set().union(*variant_sets) if variant_sets else set()
    relevant, borderline, irrelevant = [], [], []
    for p in postings:
        tokens = title_tokens(p.get("title", ""))
        if any(vs <= tokens for vs in variant_sets):
            relevant.append(p)
        elif tokens & core_words:
            borderline.append(p)
        else:
            irrelevant.append(p)
    return relevant, borderline, irrelevant


def _llm_relevance(borderline: list[dict[str, Any]], role: str) -> tuple[list[dict[str, Any]], str | None]:
    if not borderline:
        return [], None
    sample = borderline[:120]  # one cheap call; the rest are dropped
    listing = "\n".join(f"{p['id']}: {p['title']} @ {p['company']}" for p in sample)
    try:
        batch = llm.structured(RelevanceBatch, [SystemMessage(RELEVANCE_SYSTEM), HumanMessage(f"Target role: {role}\n\n{listing}")])
    except Exception as exc:
        return [], f"Relevance check failed ({type(exc).__name__}); dropped {len(borderline)} borderline titles."
    keep_ids = {v.posting_id for v in batch.verdicts if v.relevant}
    return [p for p in sample if p["id"] in keep_ids], None


def dedupe_filter(state: ScoutState) -> dict[str, Any]:
    """Collect this round's tool results, dedupe, and drop irrelevant postings."""
    raw: list[dict[str, Any]] = []
    warnings: list[str] = []
    for msg in state.get("messages", []):
        if isinstance(msg, ToolMessage):
            artifact = msg.artifact or {}
            raw.extend(artifact.get("postings", []))
            if artifact.get("error"):
                warnings.append(f"search_jobs({artifact.get('query')}): {artifact['error']}")
            if msg.status == "error":
                warnings.append(f"search_jobs tool error: {str(msg.content)[:200]}")

    existing = state.get("postings", [])
    fresh = dedupe(existing, raw)
    plan = state["search_plan"]
    relevant, borderline, irrelevant = classify_titles(fresh, plan.title_variants + [state["parsed"].role])
    kept_borderline, err = _llm_relevance(borderline, state["parsed"].role)
    if err:
        warnings.append(err)

    postings = existing + relevant + kept_borderline
    note = (
        f"Fetch round {state.get('fetch_retries', 0)}: {len(raw)} fetched, {len(fresh)} new after dedupe, "
        f"{len(relevant) + len(kept_borderline)} relevant ({len(irrelevant)} off-topic and "
        f"{len(borderline) - len(kept_borderline)} borderline titles dropped). Total relevant: {len(postings)}."
    )
    return {
        "postings": postings,
        "postings_fetched": state.get("postings_fetched", 0) + len(raw),
        "warnings": warnings + [note],
    }


def route_enough_postings(state: ScoutState) -> Literal["too_few", "enough"]:
    """Routing decision 2: enough postings -> analyse; too few -> broaden and fetch again
    (at most MAX_BROADEN_RETRIES times, then analyse what we have)."""
    if len(state.get("postings", [])) >= ENOUGH_POSTINGS:
        return "enough"
    if state.get("fetch_retries", 0) >= MAX_BROADEN_RETRIES:
        return "enough"  # retries used up: continue honestly with what we have
    return "too_few"


# ------------------------------------------------------------------ broaden
def broaden(state: ScoutState) -> dict[str, Any]:
    """Widen the plan: more title variants, wider location, older postings.
    Also clears the message history so the next fetch round starts fresh."""
    plan = state["search_plan"]
    retry = state.get("fetch_retries", 0) + 1
    warnings: list[str] = []
    try:
        suggestion = llm.structured(
            BroadenSuggestion,
            [SystemMessage(BROADEN_SYSTEM), HumanMessage(f"Role: {state['parsed'].role}\nCurrent plan: {plan.model_dump_json()}\nFound: {len(state.get('postings', []))} postings")],
        )
    except Exception as exc:
        warnings.append(f"Broaden suggestion failed ({type(exc).__name__}); widened location and recency only.")
        suggestion = BroadenSuggestion(extra_title_variants=[], wider_where="")

    known = {t.lower() for t in plan.title_variants}
    extra = [t for t in suggestion.extra_title_variants if t.strip() and t.lower() not in known][:3]
    # keep at most 5 titles: the original ones first, but always make room for the new ones
    variants = plan.title_variants[: 5 - len(extra)] + extra
    # second retry always goes to the whole country if the model kept the same place
    where = suggestion.wider_where.strip()
    if where.lower() == plan.where.lower() and retry >= 2:
        where = ""
    days = min(max(plan.max_days_old * 2, 60), 120)
    new_plan = plan.model_copy(update={"title_variants": variants, "where": where, "max_days_old": days})
    change = (
        f"Broaden {retry}: titles {variants}, location '{plan.where or 'whole country'}' -> "
        f"'{where or 'whole country'}', last {plan.max_days_old} -> {days} days."
    )
    return {
        "search_plan": new_plan,
        "fetch_retries": retry,
        "tool_calls_used": 0,
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
        "warnings": warnings + [f"Too few postings ({len(state.get('postings', []))}); {change}"],
    }

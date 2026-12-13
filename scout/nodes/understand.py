"""intake -> assess_clarity -> (clarify -> assess_clarity)* : understanding the request."""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from scout import llm
from scout.constants import MAX_CLARIFY_ROUNDS
from scout.models import ClarityCheck, ParsedRequest
from scout.prompts import CLARITY_SYSTEM
from scout.state import ScoutState

PREFS_NAMESPACE = "preferences"


def intake(state: ScoutState, runtime: Runtime) -> dict[str, Any]:
    """Clean the raw request, reset per-run counters, load remembered preferences."""
    request = " ".join((state.get("raw_request") or "").split())
    prefs: dict[str, str] = {}
    store = runtime.store
    if store is not None and state.get("user_id"):
        item = store.get((PREFS_NAMESPACE, state["user_id"]), "defaults")
        if item is not None:
            prefs = dict(item.value)
    return {
        "raw_request": request,
        "preferences": prefs,
        "clarify_rounds": 0,
        "qa_log": [],
        "assumptions": [],
        "fetch_retries": 0,
        "tool_calls_used": 0,
        "postings": [],
        "postings_fetched": 0,
    }


def _naive_parse(request: str) -> ParsedRequest:
    """Used only if the LLM is down: 'Role, Location' split on the first comma."""
    role, _, location = request.partition(",")
    return ParsedRequest(role=role.strip() or request, location=location.strip())


def assess_clarity(state: ScoutState) -> dict[str, Any]:
    """LLM decides if the request is clear (structured ClarityCheck).

    If it is still unclear after MAX_CLARIFY_ROUNDS, we stop asking: the
    model's fallback assumptions are recorded and the request is treated as clear.
    """
    rounds = state.get("clarify_rounds", 0)
    qa_text = "\n".join(
        f"Round {i + 1} questions: {qa['questions']}\nUser answered: {qa['answer']!r}"
        for i, qa in enumerate(state.get("qa_log", []))
    )
    prefs = state.get("preferences") or {}
    user = (
        f"Hiring request: {state['raw_request']!r}\n"
        + (f"Earlier clarification:\n{qa_text}\n" if qa_text else "")
        + (f"User's usual preferences from earlier runs: {json.dumps(prefs)}\n" if prefs else "")
    )
    warnings: list[str] = []
    try:
        check = llm.structured(ClarityCheck, [SystemMessage(CLARITY_SYSTEM), HumanMessage(user)])
    except Exception as exc:  # LLM down: carry on with a naive parse instead of crashing
        warnings.append(f"Clarity check failed ({type(exc).__name__}); used a simple 'role, location' parse.")
        check = ClarityCheck(is_clear=True, parsed=_naive_parse(state["raw_request"]))

    # Guard rails the model cannot talk its way around.
    if not check.parsed.role.strip():
        check.is_clear = False
        if not check.questions:
            check.questions = ["Which role are you hiring for?"]
    if not check.is_clear and not check.questions:
        check.questions = [f"Could you describe the role and location more specifically? ({'; '.join(check.ambiguities) or 'e.g. job title and city'})"]
    check.questions = check.questions[:3]

    assumptions = list(state.get("assumptions", []))
    if not check.is_clear and rounds >= MAX_CLARIFY_ROUNDS:
        made = check.fallback_assumptions or [
            f"Proceeding with role '{check.parsed.role or state['raw_request']}' and location "
            f"'{check.parsed.location or 'whole country'}' as stated."
        ]
        assumptions += made
        warnings.append(f"Request still ambiguous after {rounds} clarification rounds; proceeded with assumptions.")
        check.is_clear = True

    if not check.parsed.country_code and prefs.get("country"):
        check.parsed.country_code = prefs["country"]
        assumptions.append(f"Country not stated; used your usual country '{prefs['country']}'.")

    return {"clarity": check, "parsed": check.parsed, "assumptions": assumptions, "warnings": warnings}


def route_clarity(state: ScoutState) -> Literal["unclear", "clear"]:
    """Routing decision 1: request clear -> skip the pause; not clear -> ask."""
    clarity = state["clarity"]
    if clarity.is_clear or state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        return "clear"
    return "unclear"


def _answer_text(answer: Any) -> str:
    if isinstance(answer, dict):
        answer = answer.get("answers", answer.get("answer", answer))
    if isinstance(answer, (list, tuple)):
        return " | ".join(str(a) for a in answer)
    return str(answer).strip()


def clarify(state: ScoutState) -> dict[str, Any]:
    """Human-in-the-loop pause. interrupt() stops the run here and saves the state
    in the checkpointer; Command(resume=answers) restarts this node with the answers."""
    questions = state["clarity"].questions
    answer = interrupt(
        {
            "type": "clarify",
            "round": state.get("clarify_rounds", 0) + 1,
            "questions": questions,
            "ambiguities": state["clarity"].ambiguities,
        }
    )
    return {
        "qa_log": state.get("qa_log", []) + [{"questions": questions, "answer": _answer_text(answer)}],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }

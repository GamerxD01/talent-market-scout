"""The graph state. Every node reads from and writes to this one typed dict.

Fields with `Annotated[..., reducer]` are merged by the reducer instead of being
overwritten: lists of warnings and batch results grow, messages use LangGraph's
add_messages so the tool loop works.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from scout.models import ClarityCheck, MarketBrief, ParsedRequest, SearchPlan


class ScoutState(TypedDict, total=False):
    # ---- input
    raw_request: str            # the hiring request exactly as typed, e.g. "Engineer, Texas"
    user_id: str                # who is asking; key for long-term preferences in the Store
    auto_approve: bool          # True = skip the plan-approval pause (--auto-approve)
    preferences: dict[str, str]  # remembered from earlier runs via the Store, e.g. {"country": "in", "currency": "INR"}

    # ---- understanding the request
    parsed: ParsedRequest       # role / location / country / seniority / work mode / currency
    clarity: ClarityCheck       # latest LLM verdict: is it clear, what is ambiguous, which questions
    clarify_rounds: int         # how many times we paused to ask (capped by MAX_CLARIFY_ROUNDS)
    qa_log: list[dict[str, Any]]  # every question round: {"questions": [...], "answer": "..."}
    assumptions: list[str]      # assumptions we made ourselves when the user stayed vague

    # ---- searching
    search_plan: SearchPlan     # titles, country, where, recency, target count, currency
    messages: Annotated[list[AnyMessage], add_messages]  # model <-> search_jobs tool conversation (one fetch round)
    tool_calls_used: int        # search_jobs calls in the current round (capped by MAX_TOOL_CALLS_PER_ROUND)
    postings_fetched: int       # raw postings returned by Adzuna over all rounds, before dedupe
    postings: list[dict[str, Any]]  # deduped, relevant postings (slimmed Adzuna records)
    fetch_retries: int          # how many times we broadened and fetched again (capped by MAX_BROADEN_RETRIES)

    # ---- analysis
    batch_results: Annotated[list[dict[str, Any]], operator.add]  # one entry per parallel batch (Send API)
    analysis: dict[str, Any]    # merged numbers: demand, salary, skills, outlook signals (all computed in code)

    # ---- output
    brief: MarketBrief          # the final structured brief
    warnings: Annotated[list[str], operator.add]  # API errors, low data, truncation... shown in run_notes


class BatchInput(TypedDict):
    """What one parallel analyse_batch worker receives through Send."""

    batch_index: int
    postings: list[dict[str, Any]]
    country: str
    currency: str

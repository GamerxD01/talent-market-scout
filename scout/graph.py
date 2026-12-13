"""Builds the LangGraph StateGraph. Read this file top to bottom to see the whole agent."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from scout.nodes.analyse import analyse_batch, fan_out_batches, merge_results, prepare_batches
from scout.nodes.brief import write_brief
from scout.nodes.search import (
    approve_plan,
    broaden,
    dedupe_filter,
    fetch_agent,
    plan_search,
    route_after_fetch_agent,
    route_enough_postings,
)
from scout.nodes.understand import assess_clarity, clarify, intake, route_clarity
from scout.state import ScoutState
from scout.tools.adzuna import search_jobs


# Our Pydantic models live inside the state, so the checkpointer must be allowed
# to restore them when a paused run resumes.
CHECKPOINT_TYPES = [
    ("scout.models", name)
    for name in ("ClarityCheck", "ParsedRequest", "SearchPlan", "MarketBrief", "Insight", "Recommendations",
                 "SalaryBand", "HiringOutlook", "RunNotes")
]


def new_checkpointer() -> MemorySaver:
    """MemorySaver keeps every thread's state in memory, keyed by thread_id."""
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))


def persistent_checkpointer(path: str = ".cache/checkpoints.db"):
    """SQLite checkpointer: a paused run survives the process exiting (CLI --persist)."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn, serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))


def build_graph(checkpointer=None, store: BaseStore | None = None):
    g = StateGraph(ScoutState)

    # ---- nodes
    g.add_node("intake", intake)
    g.add_node("assess_clarity", assess_clarity)
    g.add_node("clarify", clarify)                    # interrupt() #1
    g.add_node("plan_search", plan_search)
    g.add_node("approve_plan", approve_plan)          # interrupt() #2 (skipped with --auto-approve)
    g.add_node("fetch_agent", fetch_agent)            # model with bind_tools([search_jobs])
    g.add_node("tools", ToolNode([search_jobs]))      # executes the model's tool calls
    g.add_node("dedupe_filter", dedupe_filter)
    g.add_node("broaden", broaden)
    g.add_node("prepare_batches", prepare_batches)
    g.add_node("analyse_batch", analyse_batch)        # runs once per batch, in parallel (Send)
    g.add_node("merge_results", merge_results)
    g.add_node("write_brief", write_brief)

    # ---- edges
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    # Routing decision 1: clear -> skip the pause; not clear -> clarify
    g.add_conditional_edges("assess_clarity", route_clarity, {"unclear": "clarify", "clear": "plan_search"})
    g.add_edge("clarify", "assess_clarity")           # re-check clarity after every answer
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_agent")
    # Tool loop: model asks for searches -> ToolNode runs them -> back to the model
    g.add_conditional_edges("fetch_agent", route_after_fetch_agent, ["tools", "dedupe_filter"])
    g.add_edge("tools", "fetch_agent")
    # Routing decision 2: enough postings -> analyse; too few -> broaden (max 2) and fetch again
    g.add_conditional_edges("dedupe_filter", route_enough_postings, {"too_few": "broaden", "enough": "prepare_batches"})
    g.add_edge("broaden", "fetch_agent")
    # Fan-out: one analyse_batch per batch via Send, all joined in merge_results
    g.add_conditional_edges("prepare_batches", fan_out_batches, ["analyse_batch", "merge_results"])
    g.add_edge("analyse_batch", "merge_results")
    g.add_edge("merge_results", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or new_checkpointer(), store=store)


def default_store() -> BaseStore:
    """SQLite-backed Store so user preferences survive restarts; in-memory if that fails."""
    path = os.getenv("SCOUT_STORE_PATH", ".cache/store.db")
    try:
        from langgraph.store.sqlite import SqliteStore

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        store = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
        store.setup()
        return store
    except Exception:
        return InMemoryStore()


def export_mermaid(path: str = "docs/graph.md") -> str:
    """Write the compiled graph as a Mermaid diagram (python -m scout.graph)."""
    mermaid = build_graph().get_graph().draw_mermaid()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        "# Agent graph\n\nGenerated with `build_graph().get_graph().draw_mermaid()` "
        "(`python -m scout.graph`).\n\n```mermaid\n" + mermaid + "```\n",
        encoding="utf-8",
    )
    return mermaid


if __name__ == "__main__":
    print(export_mermaid())

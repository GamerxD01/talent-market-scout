"""CLI:  python -m scout "Data Analyst, Bangalore" [--auto-approve] [--thread-id ID] [--out DIR]

Streams the graph, prints each finished step, and when the graph pauses with
interrupt() it shows the questions, reads your answers and resumes the SAME
thread with Command(resume=...).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from scout.graph import build_graph, default_store, persistent_checkpointer
from scout.render import render_markdown

load_dotenv()


# Optional transcript (--transcript FILE): every printed line and typed answer
# with its time offset, e.g. for replaying a real run in a demo video.
_T0 = time.monotonic()
_TRANSCRIPT: list[dict[str, Any]] | None = None


def _record(kind: str, text: str) -> None:
    if _TRANSCRIPT is not None:
        _TRANSCRIPT.append({"t": round(time.monotonic() - _T0, 2), "kind": kind, "text": text})


def _say(text: str = "") -> None:
    print(text, flush=True)
    _record("out", text)


def _input(prompt: str) -> str:
    _record("prompt", prompt)
    answer = input(prompt)
    _record("in", answer)
    return answer


def _describe(node: str, update: dict[str, Any] | None) -> str:
    """One readable line per finished node."""
    update = update or {}
    if node == "assess_clarity" and "clarity" in update:
        c = update["clarity"]
        p = c.parsed
        return f"assess_clarity  -> {'clear' if c.is_clear else 'needs clarification'} (role={p.role!r}, location={p.location!r}, country={p.country_code!r})"
    if node == "plan_search" and "search_plan" in update:
        sp = update["search_plan"]
        return f"plan_search     -> titles={sp.title_variants} country={sp.country} where={sp.where!r} last {sp.max_days_old} days"
    if node == "fetch_agent":
        msgs = update.get("messages") or []
        calls = msgs[-1].tool_calls if msgs and getattr(msgs[-1], "tool_calls", None) else []
        if calls:
            return "fetch_agent     -> model calls " + "; ".join(f"search_jobs({c['args'].get('what')!r}, pages={c['args'].get('pages', 1)})" for c in calls)
        return "fetch_agent     -> done searching"
    if node == "tools":
        return "tools           -> " + " | ".join(str(m.content)[:90] for m in update.get("messages", []))
    if node == "dedupe_filter":
        return "dedupe_filter   -> " + (update.get("warnings") or [""])[-1]
    if node == "broaden":
        return "broaden         -> " + (update.get("warnings") or [""])[-1]
    if node == "analyse_batch":
        b = (update.get("batch_results") or [{}])[0]
        return f"analyse_batch   -> batch {b.get('batch_index')}: {b.get('n_postings')} postings"
    if node == "merge_results" and "analysis" in update:
        a = update["analysis"]
        return f"merge_results   -> {a['n_postings']} postings, {a['salary']['n_used']} usable salaries, {len(a['skills']['top'])} skills"
    if node == "write_brief":
        return "write_brief     -> brief ready"
    return f"{node:<15} -> ok"


def _ask_clarify(payload: dict[str, Any]) -> str:
    _say(f"\n? The agent needs a bit more detail (round {payload.get('round')}):")
    answers = []
    for i, q in enumerate(payload["questions"], 1):
        answers.append(_input(f"  {i}. {q}\n     > ").strip() or "no preference")
    return " | ".join(answers)


def _ask_plan(payload: dict[str, Any]) -> dict[str, Any]:
    plan = payload["plan"]
    _say("\n? Search plan:")
    for k, v in plan.items():
        _say(f"    {k}: {v}")
    reply = _input("  Approve? [Enter = yes, or type edits like  where=Austin, max_days_old=60, title_variants=SDE|Backend Engineer]\n  > ").strip()
    if not reply or reply.lower() in {"y", "yes", "ok"}:
        return {"approved": True}
    edits: dict[str, Any] = {}
    for part in reply.split(","):
        if "=" in part:
            key, value = (s.strip() for s in part.split("=", 1))
            if key == "title_variants":
                edits[key] = [t.strip() for t in value.split("|") if t.strip()]
            elif key in {"max_days_old", "target_postings"} and value.isdigit():
                edits[key] = int(value)
            else:
                edits[key] = value
    return {"approved": True, "edits": edits}


def run(request: str | None, auto_approve: bool, thread_id: str, out_dir: Path | None, user_id: str, persist: bool = False) -> Path:
    checkpointer = persistent_checkpointer() if persist else None
    graph = build_graph(checkpointer, store=default_store())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
    qa_record: list[dict[str, Any]] = []

    existing = graph.get_state(config)
    if persist and existing.next:
        # --persist: this thread was paused in an earlier process. Pick up where it stopped.
        request = existing.values.get("raw_request", request)
        _say(f"Talent Market Scout · resuming paused thread {thread_id}\nRequest: {request!r}\n")
        pending = existing.tasks[0].interrupts[0].value if existing.tasks and existing.tasks[0].interrupts else None
        if pending is None:
            payload: Any = None  # paused between steps: just continue
        elif pending.get("type") == "clarify":
            answer = _ask_clarify(pending)
            qa_record.append({"questions": pending["questions"], "answer": answer})
            payload = Command(resume=answer)
        else:
            payload = Command(resume=_ask_plan(pending))
    else:
        if not request:
            raise SystemExit("Give a hiring request, e.g. python -m scout \"Data Analyst, Bangalore\"")
        _say(f"Talent Market Scout · thread {thread_id}\nRequest: {request!r}\n")
        payload = {"raw_request": request, "auto_approve": auto_approve, "user_id": user_id}
    while True:
        interrupted = None
        for chunk in graph.stream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = update[0].value
                else:
                    _say("  ✓ " + _describe(node, update))
        if interrupted is None:
            break
        if interrupted.get("type") == "clarify":
            answer = _ask_clarify(interrupted)
            qa_record.append({"questions": interrupted["questions"], "answer": answer})
        else:
            answer = _ask_plan(interrupted)
        _say("  ↻ resuming the same thread with Command(resume=...)\n")
        payload = Command(resume=answer)  # same thread_id -> continues from the paused node

    values = graph.get_state(config).values
    brief = values["brief"]
    # questions.json comes from the saved state, so it is complete even for a run resumed with --persist
    qa_record = [{"questions": qa["questions"], "answer": qa["answer"]} for qa in values.get("qa_log", [])]
    out = out_dir or Path("outputs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    (out / "questions.json").write_text(
        json.dumps({"request": values.get("raw_request", request), "thread_id": thread_id, "clarifications": qa_record, "assumptions": values.get("assumptions", [])}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _say(f"\nHiring outlook: {brief.hiring_outlook.rating} — {brief.hiring_outlook.reason}")
    _say(f"Saved brief to {out / 'brief.md'} and {out / 'brief.json'}")
    return out


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # ₹ and ✓ on Windows consoles
    parser = argparse.ArgumentParser(prog="python -m scout", description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--auto-approve", action="store_true", help="Skip the search-plan approval pause")
    parser.add_argument("--thread-id", default=None, help="Checkpoint thread id (default: random)")
    parser.add_argument("--user-id", default="default", help="Key for remembered preferences")
    parser.add_argument("--out", default=None, help="Output folder (default: outputs/<timestamp>)")
    parser.add_argument(
        "--persist", action="store_true",
        help="Save checkpoints to .cache/checkpoints.db so a paused run can be resumed later with the same --thread-id",
    )
    parser.add_argument("--transcript", default=None, help="Also save a timed transcript of this session (JSON)")
    args = parser.parse_args(argv)
    parser_transcript = args.transcript
    if parser_transcript:
        global _TRANSCRIPT
        _TRANSCRIPT = []
    if args.persist and not args.thread_id:
        args.thread_id = uuid.uuid4().hex[:8]
        print(f"(--persist) thread id: {args.thread_id}  -> resume later with: python -m scout --persist --thread-id {args.thread_id}")
    try:
        run(args.request, args.auto_approve, args.thread_id or uuid.uuid4().hex[:8], Path(args.out) if args.out else None, args.user_id, args.persist)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped." + (f" The paused run is saved: python -m scout --persist --thread-id {args.thread_id}" if args.persist else ""))
    finally:
        if parser_transcript and _TRANSCRIPT is not None:
            Path(parser_transcript).parent.mkdir(parents=True, exist_ok=True)
            Path(parser_transcript).write_text(json.dumps(_TRANSCRIPT, indent=1, ensure_ascii=False), encoding="utf-8")
    # Some provider SDKs leave background threads running, which kept the process
    # alive for ~2 minutes after the brief was saved. Everything is written: exit now.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

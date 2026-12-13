"""write_brief: facts are built in code; the LLM only turns them into sentences.

Each fact carries its numbers, its posting count, its evidence posting ids and
its confidence. The LLM writes one sentence per fact. If a sentence contains a
number that is not in the fact, we throw the sentence away and use a plain
template instead, so every number in the brief traces back to real postings.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime

from scout import llm
from scout.analysis.outlook import confidence_for
from scout.constants import SALARY_WIDE_SPREAD
from scout.models import (
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.nodes.understand import PREFS_NAMESPACE
from scout.prompts import BRIEF_SYSTEM
from scout.render import money, pct
from scout.state import ScoutState


def build_facts(analysis: dict[str, Any], location: str) -> list[dict[str, Any]]:
    """Facts with pre-formatted numbers. 'template' is the fallback sentence."""
    n = analysis["n_postings"]
    d, s, sk = analysis["demand"], analysis["salary"], analysis["skills"]
    cur = s["currency"]
    facts: list[dict[str, Any]] = []

    if n == 0:
        return [{
            "fact_id": "volume", "n": 0, "confidence": "Low", "evidence": [],
            "template": f"No relevant postings were found for this role in {location}, even after broadening the search.",
        }]

    facts.append({
        "fact_id": "volume", "n": n, "confidence": confidence_for(n), "evidence": d["recent_posting_ids"][:15],
        "numbers": {"relevant_postings": n, "posted_last_7_days": pct(d["share_last_7_days"]),
                    "posted_last_30_days": pct(d["share_last_30_days"]), "median_age_days": d["median_age_days"]},
        "template": f"{n} relevant open postings; {pct(d['share_last_30_days'])} were posted in the last 30 days "
                    f"and {pct(d['share_last_7_days'])} in the last 7 days (median age {d['median_age_days']} days).",
    })

    if d["top_employers"]:
        top = d["top_employers"][:5]
        top_n = sum(e["n_postings"] for e in top)
        names = ", ".join(f"{e['name']} ({e['n_postings']})" for e in top)
        facts.append({
            "fact_id": "employers", "n": top_n, "confidence": confidence_for(top_n),
            "evidence": [pid for e in top for pid in e["posting_ids"][:3]],
            "numbers": {"distinct_employers": d["distinct_employers"], "top_employers_with_counts": names},
            "template": f"{d['distinct_employers']} different employers are hiring; the most active are {names}.",
        })

    if s["enough_for_band"]:
        wide = s["spread"] is not None and s["spread"] > SALARY_WIDE_SPREAD
        facts.append({
            "fact_id": "pay", "n": s["n_used"], "confidence": confidence_for(s["n_used"], inconsistent=wide),
            "evidence": s["posting_ids"][:15],
            "numbers": {"median_annual_pay": money(s["median"], cur), "p25": money(s["p25"], cur), "p75": money(s["p75"], cur),
                        "postings_with_disclosed_pay": s["n_used"]},
            "template": f"Median disclosed pay is {money(s['median'], cur)} a year; the middle 50% earn "
                        f"{money(s['p25'], cur)} to {money(s['p75'], cur)} (from {s['n_used']} postings that state pay).",
        })
    facts.append({
        "fact_id": "pay_disclosure", "n": n, "confidence": confidence_for(n), "evidence": s["posting_ids"][:10],
        "numbers": {"share_disclosing_pay": pct(s["disclosure_share"]), "postings_disclosing_pay": s["n_disclosed"],
                    "predicted_salaries_excluded": s["n_predicted_excluded"]},
        "template": f"Only {pct(s['disclosure_share'])} of postings ({s['n_disclosed']} of {n}) state their pay; "
                    f"{s['n_predicted_excluded']} Adzuna-estimated salaries were excluded."
                    if s["disclosure_share"] < 0.5 else
                    f"{pct(s['disclosure_share'])} of postings ({s['n_disclosed']} of {n}) state their pay; "
                    f"{s['n_predicted_excluded']} Adzuna-estimated salaries were excluded.",
    })

    top_skills = sk["top"][:6]
    if top_skills:
        base = sk["n_postings_with_skills"]
        names = ", ".join(f"{r['skill']} ({pct(r['share'])})" for r in top_skills)
        facts.append({
            "fact_id": "skills", "n": base, "confidence": confidence_for(top_skills[0]["n_postings"]),
            "evidence": sorted({pid for r in top_skills[:3] for pid in r["posting_ids"][:5]}),
            "numbers": {"postings_with_skills_listed": base, "top_skills_with_share": names},
            "template": f"Most requested skills across {base} postings: {names}. "
                        "These shares are lower bounds, because Adzuna only returns description snippets.",
        })
    return facts


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers_in(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUM.findall(text)}


def sentence_is_grounded(text: str, fact: dict[str, Any]) -> bool:
    """Every number in the sentence must appear in the fact's numbers/template."""
    allowed = _numbers_in(fact["template"] + " " + json.dumps(fact.get("numbers", {}), ensure_ascii=False))
    return _numbers_in(text) <= allowed


def write_brief(state: ScoutState, runtime: Runtime) -> dict[str, Any]:
    analysis = state["analysis"]
    plan = state["search_plan"]
    parsed = state["parsed"]
    location = plan.where or parsed.location or plan.country.upper()
    facts = build_facts(analysis, location)
    outlook = analysis["outlook"]
    warnings: list[str] = []

    prompt = {
        "role": parsed.role, "location": location,
        "facts": [{k: f[k] for k in ("fact_id", "numbers", "template", "confidence", "n") if k in f} for f in facts],
        "observed_titles": analysis["demand"].get("top_titles", []),
        "hiring_outlook": outlook["rating"], "outlook_signals": outlook["signals"], "outlook_inputs": outlook["inputs"],
        "assumptions": state.get("assumptions", []),
    }
    try:
        draft = llm.structured(BriefDraft, [SystemMessage(BRIEF_SYSTEM), HumanMessage(json.dumps(prompt, ensure_ascii=False, indent=1))])
    except Exception as exc:
        warnings.append(f"Brief writer failed ({type(exc).__name__}); used template sentences.")
        draft = None

    llm_text = {i.fact_id: i.text for i in draft.insights} if draft else {}
    insights = []
    for f in facts:
        text = llm_text.get(f["fact_id"], "")
        if not text or not sentence_is_grounded(text, f):
            text = f["template"]
        insights.append(Insight(text=text, confidence=f["confidence"], n_postings=f["n"], evidence_posting_ids=f["evidence"]))

    n = analysis["n_postings"]
    summary = draft.summary if draft and draft.summary.strip() else " ".join(f["template"] for f in facts[:2])
    if draft and not sentence_is_grounded(summary, {"template": " ".join(f["template"] for f in facts), "numbers": {}}):
        warnings.append("Summary contained numbers not found in the facts; replaced with template text.")
        summary = " ".join(f["template"] for f in facts[:2])

    top_titles = [t["title"] for t in analysis["demand"].get("top_titles", [])]
    title = draft.recommended_title.strip() if draft and draft.recommended_title.strip() and top_titles else (top_titles[0] if top_titles else parsed.role)

    sig = outlook["inputs"]
    reason = (draft.outlook_reason.strip() if draft and draft.outlook_reason.strip() else
              f"{sig['n_postings']} postings from {sig['distinct_employers']} employers, "
              f"{pct(sig['share_last_30_days'])} posted in the last 30 days.")
    if not sentence_is_grounded(reason, {"template": json.dumps(sig) + " " + " ".join(f["template"] for f in facts), "numbers": {}}):
        reason = f"{sig['n_postings']} postings from {sig['distinct_employers']} employers, {pct(sig['share_last_30_days'])} posted in the last 30 days."
    rating = outlook["rating"]
    if n == 0:
        # No market data at all: the score-based rule would say "Favourable", which
        # would be misleading. A role with no postings to compare against is treated
        # as hard to fill, and the reason says plainly that this is not evidence-based.
        rating = "Hard to fill"
        reason = "No relevant postings were found even after broadening, so there is no market data; treat this rating as Low confidence."
    elif outlook["low_data"]:
        reason += " (Low confidence: very few postings.)"

    s = analysis["salary"]
    band = SalaryBand(min=s["p25"] if s["enough_for_band"] else None, max=s["p75"] if s["enough_for_band"] else None, currency=s["currency"])

    # Limits of the data source, stated in every brief so nobody over-reads it.
    warnings += [
        "Skill shares are lower bounds: Adzuna returns description snippets, not full job descriptions.",
        "Hiring outlook uses employer-demand signals only; Adzuna has no candidate-supply data.",
    ]
    all_warnings = list(state.get("warnings", [])) + warnings
    qa = state.get("qa_log", [])
    brief = MarketBrief(
        role=parsed.role,
        location=location,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary=summary,
        insights=insights,
        recommendations=Recommendations(job_title=title, salary_band=band, top_skills=[r["skill"] for r in analysis["skills"]["top"][:6]]),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(
            # one entry per clarification round, lined up with answers_given
            questions_asked=[" / ".join(round_["questions"]) for round_ in qa],
            answers_given=[round_["answer"] for round_ in qa],
            postings_fetched=state.get("postings_fetched", 0),
            postings_analysed=n,
            broaden_retries_used=state.get("fetch_retries", 0),
            assumptions=state.get("assumptions", []),
            warnings=all_warnings,
        ),
    )

    # Long-term memory: remember this user's country/currency for next time.
    if runtime.store is not None and state.get("user_id"):
        runtime.store.put((PREFS_NAMESPACE, state["user_id"]), "defaults", {"country": plan.country, "currency": plan.currency})
    return {"brief": brief, "warnings": warnings}

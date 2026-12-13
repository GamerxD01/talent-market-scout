"""prepare_batches -> analyse_batch x N (parallel, Send API) -> merge_results

The LLM is used for one thing here: reading each snippet and listing skills.
Every number (counts, shares, medians, percentiles) is computed in Python.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout import llm
from scout.analysis.demand import demand_stats, posting_age_days
from scout.analysis.outlook import outlook_signals
from scout.analysis.salary import posting_salary, salary_stats
from scout.analysis.skills import count_skills, keyword_skills, normalise_posting_skills
from scout.constants import ANALYSIS_BATCH_SIZE, MAX_POSTINGS_TO_ANALYSE, SKILL_EXTRACT_CHUNK
from scout.models import SkillExtraction
from scout.prompts import SKILLS_SYSTEM
from scout.state import BatchInput, ScoutState


def prepare_batches(state: ScoutState) -> dict[str, Any]:
    """Most recent first, capped so cost stays bounded."""
    postings = sorted(state.get("postings", []), key=lambda p: p.get("created", ""), reverse=True)
    warnings: list[str] = []
    if len(postings) > MAX_POSTINGS_TO_ANALYSE:
        warnings.append(f"{len(postings)} relevant postings; analysed the {MAX_POSTINGS_TO_ANALYSE} most recent.")
        postings = postings[:MAX_POSTINGS_TO_ANALYSE]
    if not postings:
        warnings.append("No relevant postings found, even after broadening. The brief reports this instead of guessing.")
    return {"postings": postings, "warnings": warnings}


def fan_out_batches(state: ScoutState) -> list[Send] | str:
    """Split postings into batches of ANALYSIS_BATCH_SIZE and run analyse_batch on
    each one in parallel. Results come back through the operator.add reducer."""
    postings = state.get("postings", [])
    if not postings:
        return "merge_results"
    plan = state["search_plan"]
    return [
        Send(
            "analyse_batch",
            BatchInput(batch_index=i // ANALYSIS_BATCH_SIZE, postings=postings[i : i + ANALYSIS_BATCH_SIZE], country=plan.country, currency=plan.currency),
        )
        for i in range(0, len(postings), ANALYSIS_BATCH_SIZE)
    ]


def _extract_skills(chunk: list[dict[str, Any]]) -> tuple[dict[str, list[str]], str | None]:
    """One LLM call for up to SKILL_EXTRACT_CHUNK postings. Postings the model skips,
    or a failed call, fall back to keyword matching so no posting is silently lost."""
    listing = "\n\n".join(f"posting_id: {p['id']}\ntitle: {p['title']}\nsnippet: {p['description'][:600]}" for p in chunk)
    raw: dict[str, list[str]] = {}
    error = None
    try:
        result = llm.structured(SkillExtraction, [SystemMessage(SKILLS_SYSTEM), HumanMessage(listing)])
        ids = {p["id"] for p in chunk}
        raw = {item.posting_id: item.skills for item in result.items if item.posting_id in ids}
    except Exception as exc:
        error = f"Skill extraction failed for {len(chunk)} postings ({type(exc).__name__}); used keyword matching."
    out: dict[str, list[str]] = {}
    for p in chunk:
        if p["id"] in raw:
            out[p["id"]] = sorted(normalise_posting_skills(raw[p["id"]]))
        else:
            out[p["id"]] = sorted(keyword_skills(f"{p['title']} {p['description']}"))
    return out, error


def analyse_batch(batch: BatchInput) -> dict[str, Any]:
    """Per-posting records for one batch: skills, annual salary, age.
    Aggregation happens in merge_results (medians cannot be merged from partial medians)."""
    now = datetime.now(timezone.utc)
    postings = batch["postings"]
    skills: dict[str, list[str]] = {}
    warnings: list[str] = []
    chunks = [postings[i : i + SKILL_EXTRACT_CHUNK] for i in range(0, len(postings), SKILL_EXTRACT_CHUNK)]
    # the LLM calls for different chunks are independent, so run them side by side
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk_skills, error in pool.map(_extract_skills, chunks):
            skills.update(chunk_skills)
            if error:
                warnings.append(error)

    salaries, n_predicted, ages = [], 0, {}
    for p in postings:
        if str(p.get("salary_is_predicted", "0")) == "1":
            n_predicted += 1
        record = posting_salary(p, batch["currency"])
        if record:
            salaries.append(record)
        age = posting_age_days(p.get("created", ""), now)
        if age is not None:
            ages[p["id"]] = age

    result = {
        "batch_index": batch["batch_index"],
        "n_postings": len(postings),
        "skills": skills,
        "salaries": salaries,
        "n_predicted": n_predicted,
        "ages": ages,
    }
    return {"batch_results": [result], "warnings": warnings}


def merge_results(state: ScoutState) -> dict[str, Any]:
    """Combine all batches and compute the final numbers."""
    plan = state["search_plan"]
    postings = state.get("postings", [])
    batches = sorted(state.get("batch_results", []), key=lambda b: b["batch_index"])

    skills_by_posting: dict[str, set[str]] = {}
    salaries: list[dict[str, Any]] = []
    ages: dict[str, float] = {}
    n_predicted = 0
    for b in batches:
        skills_by_posting.update({pid: set(s) for pid, s in b["skills"].items()})
        salaries.extend(b["salaries"])
        ages.update(b["ages"])
        n_predicted += b["n_predicted"]

    demand = demand_stats(postings, ages)
    salary = salary_stats(salaries, len(postings), n_predicted, plan.currency)
    with_skills = {pid: s for pid, s in skills_by_posting.items() if s}
    skills = count_skills(with_skills)
    outlook = outlook_signals(demand, salary)

    analysis = {
        "n_postings": len(postings),
        "n_batches": len(batches),
        "demand": demand,
        "salary": salary,
        "skills": {"n_postings_with_skills": len(with_skills), "top": skills[:15]},
        "outlook": outlook,
    }
    warnings = []
    if postings and salary["n_disclosed"] < len(postings) * 0.2:
        warnings.append(
            f"Only {salary['n_disclosed']} of {len(postings)} postings disclose pay "
            f"({salary['n_predicted_excluded']} Adzuna-predicted salaries excluded)."
        )
    if salary.get("n_ambiguous_period"):
        warnings.append(
            f"{salary['n_ambiguous_period']} disclosed salaries could be annual or monthly with no clue in the text; "
            "left out of the pay band rather than guessed."
        )
    if len(batches) > 1:
        warnings.append(f"Analysed in {len(batches)} parallel batches of up to {ANALYSIS_BATCH_SIZE}.")
    return {"analysis": analysis, "warnings": warnings}

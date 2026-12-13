"""Number formatting and Markdown rendering. The Markdown is generated from the
MarketBrief JSON in code, so both files always say the same thing."""

from __future__ import annotations

from scout.models import MarketBrief

_SYMBOL = {"INR": "₹", "USD": "$", "GBP": "£", "EUR": "€", "CAD": "C$", "AUD": "A$", "SGD": "S$", "NZD": "NZ$"}


def money(value: float | None, currency: str) -> str:
    """₹6.5L, ₹1.2Cr for INR (how Indian recruiters talk); $85k for others."""
    if value is None:
        return "n/a"
    sym = _SYMBOL.get(currency, currency + " ")
    if currency == "INR":
        if value >= 1e7:
            return f"{sym}{value / 1e7:.2f}Cr"
        return f"{sym}{value / 1e5:.1f}L"
    if value >= 1e6:
        return f"{sym}{value / 1e6:.2f}M"
    return f"{sym}{value / 1e3:.0f}k"


def pct(share: float | None) -> str:
    return "n/a" if share is None else f"{share * 100:.0f}%"


def render_markdown(brief: MarketBrief) -> str:
    rec, notes = brief.recommendations, brief.run_notes
    band = rec.salary_band
    band_text = (
        f"{money(band.min, band.currency)} – {money(band.max, band.currency)} per year (middle 50% of disclosed pay)"
        if band.min is not None and band.max is not None
        else "Not enough disclosed salaries to recommend a band"
    )
    lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        f"*Generated {brief.generated_at} from live Adzuna postings.*",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring outlook: **{brief.hiring_outlook.rating}**",
        brief.hiring_outlook.reason,
        "",
        "## Key insights",
        "| Insight | Confidence | Postings |",
        "|---|---|---|",
    ]
    for ins in brief.insights:
        lines.append(f"| {ins.text} | {ins.confidence} | {ins.n_postings} |")
    lines += [
        "",
        "## Recommendations",
        f"- **Job title:** {rec.job_title}",
        f"- **Salary band:** {band_text}",
        f"- **Lead the JD with:** {', '.join(rec.top_skills) or 'n/a'}",
        "",
        "## Run notes",
        f"- Postings fetched: {notes.postings_fetched} · analysed (deduped, relevant): {notes.postings_analysed}",
        f"- Broaden retries used: {notes.broaden_retries_used}",
    ]
    if notes.questions_asked:
        lines.append("- Clarifying questions:")
        for q, a in zip(notes.questions_asked, notes.answers_given + [""] * len(notes.questions_asked)):
            lines.append(f"  - Q: {q}  \n    A: {a or '(no answer)'}")
    for a in notes.assumptions:
        lines.append(f"- Assumption: {a}")
    for w in notes.warnings:
        lines.append(f"- Note: {w}")
    lines += ["", "<details><summary>Evidence (Adzuna posting ids per insight)</summary>", ""]
    for ins in brief.insights:
        lines.append(f"- {ins.text[:80]}…: {', '.join(ins.evidence_posting_ids[:10]) or 'n/a'}")
    lines += ["", "</details>", ""]
    return "\n".join(lines)

"""Demand and volume statistics. Pure Python."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any

from scout.analysis.salary import percentile


def posting_age_days(created: str, now: datetime) -> float | None:
    """Adzuna 'created' looks like 2026-12-10T08:15:02Z."""
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


def demand_stats(postings: list[dict[str, Any]], ages: dict[str, float], top_n: int = 8) -> dict[str, Any]:
    n = len(postings)
    age_values = sorted(ages.values())
    last7 = [pid for pid, a in ages.items() if a <= 7]
    last30 = [pid for pid, a in ages.items() if a <= 30]

    employers: Counter[str] = Counter()
    employer_ids: dict[str, list[str]] = {}
    for p in postings:
        name = (p.get("company") or "").strip()
        if not name or name.lower() in {"unknown", "confidential"}:
            continue
        employers[name] += 1
        employer_ids.setdefault(name, []).append(p["id"])

    titles: Counter[str] = Counter((p.get("title") or "").strip() for p in postings if p.get("title"))
    locations: Counter[str] = Counter((p.get("location") or "").strip() for p in postings if p.get("location"))

    return {
        "n_postings": n,
        "n_with_date": len(age_values),
        "share_last_7_days": round(len(last7) / len(age_values), 3) if age_values else None,
        "share_last_30_days": round(len(last30) / len(age_values), 3) if age_values else None,
        "median_age_days": round(percentile(age_values, 0.5), 1) if age_values else None,
        "recent_posting_ids": sorted(last7, key=lambda i: ages[i])[:20],
        "distinct_employers": len(employers),
        "top_employers": [
            {"name": name, "n_postings": count, "posting_ids": employer_ids[name][:10]}
            for name, count in employers.most_common(top_n)
        ],
        "top_titles": [{"title": t, "n_postings": c} for t, c in titles.most_common(top_n)],
        "top_locations": [{"location": loc, "n_postings": c} for loc, c in locations.most_common(5)],
    }

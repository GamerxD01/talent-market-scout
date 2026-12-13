"""Hiring outlook and confidence rules (documented in constants.py)."""

from __future__ import annotations

from typing import Any

from scout.constants import (
    HIGH_CONFIDENCE_MIN,
    MEDIUM_CONFIDENCE_MIN,
    OUTLOOK_FRESH_SHARE,
    OUTLOOK_HIGH_VOLUME,
    OUTLOOK_MANY_EMPLOYERS,
    SALARY_WIDE_SPREAD,
)


def confidence_for(n: int, inconsistent: bool = False) -> str:
    """High = 30+, Medium = 10-29, Low = <10. Inconsistent data caps it at Medium."""
    if n >= HIGH_CONFIDENCE_MIN:
        level = "High"
    elif n >= MEDIUM_CONFIDENCE_MIN:
        level = "Medium"
    else:
        level = "Low"
    if inconsistent and level == "High":
        level = "Medium"
    return level


def outlook_signals(demand: dict[str, Any], salary: dict[str, Any]) -> dict[str, Any]:
    """Each signal is one point of hiring pressure."""
    signals = {
        "high_volume": demand["n_postings"] >= OUTLOOK_HIGH_VOLUME,
        "fresh_demand": (demand.get("share_last_30_days") or 0) >= OUTLOOK_FRESH_SHARE,
        "many_employers": demand.get("distinct_employers", 0) >= OUTLOOK_MANY_EMPLOYERS,
        "wide_pay_spread": bool(salary.get("spread") is not None and salary["spread"] > SALARY_WIDE_SPREAD),
    }
    score = sum(signals.values())
    if score >= 3:
        rating = "Hard to fill"
    elif score == 2:
        rating = "Competitive"
    else:
        rating = "Favourable"
    return {
        "signals": signals,
        "score": score,
        "rating": rating,
        "inputs": {
            "n_postings": demand["n_postings"],
            "share_last_30_days": demand.get("share_last_30_days"),
            "distinct_employers": demand.get("distinct_employers"),
            "pay_spread": salary.get("spread"),
            "pay_disclosure_share": salary.get("disclosure_share"),
        },
        # a verdict from very few postings is shaky; the brief says so
        "low_data": demand["n_postings"] < MEDIUM_CONFIDENCE_MIN,
    }

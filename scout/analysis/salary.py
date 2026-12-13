"""Salary normalisation and statistics. Pure Python, no LLM.

Steps for each posting:
  1. skip it if Adzuna predicted the salary (salary_is_predicted == "1")
  2. take the midpoint of salary_min / salary_max (or whichever exists)
  3. detect the pay period from the text, else from the size of the number
  4. convert to annual
Then over all postings: drop impossible values, drop Tukey outliers, report
median and the middle 50% (p25-p75).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from scout.constants import (
    ANNUAL_SALARY_BOUNDS,
    DAYS_PER_YEAR,
    DEFAULT_ANNUAL_SALARY_BOUNDS,
    HOURS_PER_YEAR,
    MIN_SALARIES_FOR_BAND,
    MONTHS_PER_YEAR,
)

Period = Literal["hourly", "daily", "monthly", "annual"]

_TEXT_PATTERNS: list[tuple[Period, re.Pattern[str]]] = [
    ("hourly", re.compile(r"per\s*hour|/\s*h(ou)?r\b|\bhourly\b|an hour\b", re.I)),
    ("daily", re.compile(r"per\s*day|/\s*day\b|\bdaily rate\b|\bday rate\b", re.I)),
    ("monthly", re.compile(r"per\s*month|/\s*month|\bmonthly\b|\bp\.?m\.?\b|per mensem", re.I)),
    ("annual", re.compile(r"per\s*(year|annum)|/\s*(yr|year)\b|\bannual(ly)?\b|\bp\.?a\.?\b|\bLPA\b|\bCTC\b", re.I)),
]

# If the text says nothing, guess the period from the size of the number.
# (upper bound, period) checked in order. e.g. a US "salary" of 25 is hourly.
_MAGNITUDE_RULES: dict[str, list[tuple[float, Period]]] = {
    "USD": [(200, "hourly"), (1_500, "daily"), (15_000, "monthly")],
    "GBP": [(150, "hourly"), (1_200, "daily"), (10_000, "monthly")],
    "EUR": [(150, "hourly"), (1_200, "daily"), (10_000, "monthly")],
    # Indian pay: under 2k is hourly, under 10k daily, under 1 lakh monthly
    "INR": [(2_000, "hourly"), (10_000, "daily"), (100_000, "monthly")],
}
_DEFAULT_MAGNITUDE = [(200, "hourly"), (1_500, "daily"), (15_000, "monthly")]

# Numbers in these ranges could honestly be either an annual or a monthly figure
# (INR 2,00,000 = 2 LPA for a fresher, or 2 lakh a month for a senior). With no
# text clue we cannot tell, so they are left out of the band and counted instead
# of being guessed.
AMBIGUOUS_RANGE: dict[str, tuple[float, float]] = {
    "INR": (100_000, 300_000),
    "USD": (15_000, 30_000),
    "GBP": (10_000, 20_000),
    "EUR": (10_000, 20_000),
}

_TO_ANNUAL: dict[Period, int] = {"hourly": HOURS_PER_YEAR, "daily": DAYS_PER_YEAR, "monthly": MONTHS_PER_YEAR, "annual": 1}


def has_period_clue(text: str) -> bool:
    return any(pattern.search(text or "") for _, pattern in _TEXT_PATTERNS)


def is_ambiguous(value: float, text: str, currency: str) -> bool:
    """True when the value alone could be annual or monthly and the text does not say."""
    low, high = AMBIGUOUS_RANGE.get(currency, (0, 0))
    return low <= value < high and not has_period_clue(text)


def detect_period(value: float, text: str, currency: str) -> Period:
    for period, pattern in _TEXT_PATTERNS:
        if pattern.search(text or ""):
            return period
    for upper, period in _MAGNITUDE_RULES.get(currency, _DEFAULT_MAGNITUDE):
        if value < upper:
            return period
    return "annual"


def posting_salary(posting: dict[str, Any], currency: str) -> dict[str, Any] | None:
    """Annual salary record for one posting, or None if pay is not disclosed."""
    if str(posting.get("salary_is_predicted", "0")) == "1":
        return None
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    values = [float(v) for v in (lo, hi) if isinstance(v, (int, float)) and v > 0]
    if not values:
        return None
    raw = sum(values) / len(values)
    text = f"{posting.get('title', '')} {posting.get('description', '')}"
    period = detect_period(raw, text, currency)
    return {
        "posting_id": posting["id"], "raw": raw, "period": period, "annual": raw * _TO_ANNUAL[period],
        "ambiguous": is_ambiguous(raw, text, currency),
    }


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile (same as numpy's default)."""
    if not sorted_values:
        raise ValueError("empty")
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (pos - low)


def salary_stats(records: list[dict[str, Any]], n_postings: int, n_predicted: int, currency: str) -> dict[str, Any]:
    """Median and middle-50% of annual pay after removing impossible values and outliers."""
    lo_bound, hi_bound = ANNUAL_SALARY_BOUNDS.get(currency, DEFAULT_ANNUAL_SALARY_BOUNDS)
    clear = [r for r in records if not r.get("ambiguous")]
    n_ambiguous = len(records) - len(clear)
    sane = [r for r in clear if lo_bound <= r["annual"] <= hi_bound]
    dropped_bounds = len(clear) - len(sane)

    kept = sane
    if len(sane) >= 8:  # Tukey fences only make sense with a few points
        vals = sorted(r["annual"] for r in sane)
        q1, q3 = percentile(vals, 0.25), percentile(vals, 0.75)
        iqr = q3 - q1
        kept = [r for r in sane if q1 - 1.5 * iqr <= r["annual"] <= q3 + 1.5 * iqr]
    dropped_outliers = len(sane) - len(kept)

    result: dict[str, Any] = {
        "currency": currency,
        "n_disclosed": len(records),
        "n_used": len(kept),
        "n_predicted_excluded": n_predicted,
        "n_ambiguous_period": n_ambiguous,
        "n_dropped_impossible": dropped_bounds,
        "n_dropped_outliers": dropped_outliers,
        "disclosure_share": round(len(records) / n_postings, 3) if n_postings else 0.0,
        "periods_seen": sorted({r["period"] for r in records}),
        "median": None,
        "p25": None,
        "p75": None,
        "spread": None,
        "enough_for_band": len(kept) >= MIN_SALARIES_FOR_BAND,
        "posting_ids": [r["posting_id"] for r in kept],
    }
    if kept:
        vals = sorted(r["annual"] for r in kept)
        result["median"] = round(percentile(vals, 0.5))
        result["p25"] = round(percentile(vals, 0.25))
        result["p75"] = round(percentile(vals, 0.75))
        if result["median"]:
            result["spread"] = round((result["p75"] - result["p25"]) / result["median"], 3)
    return result

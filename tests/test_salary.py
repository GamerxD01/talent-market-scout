from scout.analysis.salary import detect_period, percentile, posting_salary, salary_stats


def p(i, lo, hi=None, predicted="0", text=""):
    return {"id": str(i), "salary_min": lo, "salary_max": hi if hi is not None else lo, "salary_is_predicted": predicted, "title": "Engineer", "description": text}


def test_us_value_of_25_is_hourly():
    rec = posting_salary(p(1, 25), "USD")
    assert rec["period"] == "hourly"
    assert rec["annual"] == 25 * 2080


def test_text_beats_magnitude():
    # 90 per day written in the text -> daily, even though 90 alone would look hourly
    assert detect_period(90, "Rate: $90 per day", "USD") == "daily"
    assert detect_period(120000, "", "USD") == "annual"


def test_inr_monthly_is_annualised():
    rec = posting_salary(p(1, 40000, 60000), "INR")
    assert rec["period"] == "monthly"
    assert rec["annual"] == 50000 * 12


def test_inr_lpa_annual():
    assert posting_salary(p(1, 800000, 1200000), "INR")["period"] == "annual"


def test_predicted_salary_is_not_disclosed_pay():
    assert posting_salary(p(1, 100000, predicted="1"), "USD") is None


def test_missing_salary_returns_none():
    assert posting_salary({"id": "1", "salary_min": None, "salary_max": None}, "USD") is None


def test_one_sided_range_uses_the_value_given():
    rec = posting_salary({"id": "1", "salary_min": 100000, "salary_max": None, "salary_is_predicted": "0"}, "USD")
    assert rec["annual"] == 100000


def test_percentile_matches_numpy_linear():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10, 20, 30, 40, 50], 0.25) == 20


def test_stats_drop_outliers_and_impossible_values():
    recs = [{"posting_id": str(i), "annual": v, "period": "annual"} for i, v in enumerate(
        [90000, 95000, 100000, 105000, 110000, 98000, 102000, 99000, 400_000, 500])]
    s = salary_stats(recs, n_postings=20, n_predicted=3, currency="USD")
    assert s["n_dropped_impossible"] == 1          # 500 is below the USD floor
    assert s["n_dropped_outliers"] == 1            # 400k is a Tukey outlier
    assert 98000 <= s["median"] <= 102000
    assert s["disclosure_share"] == 0.5
    assert s["n_predicted_excluded"] == 3
    assert s["enough_for_band"]


def test_too_few_salaries_means_no_band():
    recs = [{"posting_id": "1", "annual": 100000, "period": "annual"}]
    s = salary_stats(recs, n_postings=40, n_predicted=0, currency="USD")
    assert not s["enough_for_band"]


def test_no_salaries_at_all():
    s = salary_stats([], n_postings=0, n_predicted=0, currency="INR")
    assert s["median"] is None and s["disclosure_share"] == 0.0


def test_ambiguous_annual_or_monthly_is_left_out_not_guessed():
    # INR 2,00,000 with no clue: 2 LPA (annual) or 2 lakh a month? We don't guess.
    rec = posting_salary(p(1, 200000), "INR")
    assert rec["ambiguous"]
    labelled = posting_salary(p(2, 200000, text="CTC 2 LPA"), "INR")
    assert not labelled["ambiguous"] and labelled["period"] == "annual"
    recs = [rec, labelled] + [posting_salary(p(i, 800000), "INR") for i in range(3, 9)]
    s = salary_stats(recs, n_postings=8, n_predicted=0, currency="INR")
    assert s["n_ambiguous_period"] == 1 and s["n_used"] == 7

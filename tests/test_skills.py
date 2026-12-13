from scout.analysis.skills import canonical, count_skills, keyword_skills, normalise_posting_skills


def test_spellings_merge():
    assert canonical("Postgres") == canonical("PostgreSQL") == canonical("postgre-sql") == "PostgreSQL"
    assert canonical("JS") == canonical("Javascript") == "JavaScript"
    assert canonical("PowerBI") == canonical("Power BI") == canonical("power-bi") == "Power BI"
    assert canonical("Node.js") == canonical("nodejs") == "Node.js"
    assert canonical("C++") == "C++" and canonical("C#") == "C#"


def test_counted_once_per_posting():
    per_posting = {
        "a": normalise_posting_skills(["Postgres", "PostgreSQL", "postgres", "SQL"]),
        "b": normalise_posting_skills(["postgresql"]),
        "c": normalise_posting_skills(["Excel"]),
    }
    rows = {r["skill"]: r for r in count_skills(per_posting)}
    assert rows["PostgreSQL"]["n_postings"] == 2          # not 4
    assert rows["PostgreSQL"]["posting_ids"] == ["a", "b"]
    assert round(rows["PostgreSQL"]["share"], 3) == 0.667


def test_unknown_skills_merge_by_folded_key():
    per_posting = {"a": normalise_posting_skills(["Power Query"]), "b": normalise_posting_skills(["power-query"]), "c": normalise_posting_skills(["Power Query"])}
    rows = count_skills(per_posting)
    assert len(rows) == 1 and rows[0]["n_postings"] == 3 and rows[0]["skill"] == "Power Query"


def test_non_skills_dropped():
    assert normalise_posting_skills(["experience", "Degree", "", "SQL"]) == {"SQL"}


def test_keyword_fallback():
    found = keyword_skills("Looking for SQL, Python and Power BI. Tableau nice to have. Let's go!")
    assert {"SQL", "Python", "Power BI", "Tableau"} <= found
    assert "Go" not in found


def test_broad_fields_are_not_skills():
    assert normalise_posting_skills(["AI", "Data Analytics", "data-science", "SQL", "Machine Learning"]) == {"SQL", "Machine Learning"}

"""Skill normalisation and counting. The LLM only extracts raw skill strings;
merging spellings and counting happen here, in code.

  "Postgres", "PostgreSQL", "postgre sql"  -> PostgreSQL
  "JS", "Javascript", "javascript."        -> JavaScript
  "PowerBI", "Power BI", "power-bi"        -> Power BI

A skill is counted once per posting, however many times the posting names it.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Iterable

# folded key -> canonical display name. Keys are produced by fold() below.
CANONICAL: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "powerbi": "Power BI", "mspowerbi": "Power BI", "microsoftpowerbi": "Power BI",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "sql": "SQL", "mysql": "MySQL", "mssql": "SQL Server", "sqlserver": "SQL Server", "tsql": "SQL Server",
    "python": "Python", "python3": "Python",
    "r": "R", "rlanguage": "R", "rprogramming": "R",
    "tableau": "Tableau", "looker": "Looker", "lookerstudio": "Looker Studio", "googledatastudio": "Looker Studio",
    "node": "Node.js", "nodejs": "Node.js",
    "react": "React", "reactjs": "React",
    "vue": "Vue.js", "vuejs": "Vue.js", "angular": "Angular", "angularjs": "Angular",
    "aws": "AWS", "amazonwebservices": "AWS", "gcp": "Google Cloud", "googlecloud": "Google Cloud",
    "googlecloudplatform": "Google Cloud", "azure": "Azure", "microsoftazure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "ml": "Machine Learning", "machinelearning": "Machine Learning",
    "ai": "AI", "artificialintelligence": "AI", "genai": "Generative AI", "generativeai": "Generative AI",
    "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "dl": "Deep Learning", "deeplearning": "Deep Learning",
    "golang": "Go", "go": "Go", "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#", "dotnet": ".NET", "net": ".NET",
    "java": "Java", "spring": "Spring", "springboot": "Spring Boot",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "matlab": "MATLAB",
    "git": "Git", "github": "GitHub", "cicd": "CI/CD",
    "etl": "ETL", "datavisualization": "Data Visualization", "dataviz": "Data Visualization",
    "statistics": "Statistics", "stats": "Statistics", "statisticalanalysis": "Statistics",
    "pandas": "pandas", "numpy": "NumPy", "spark": "Spark", "apachespark": "Spark", "pyspark": "PySpark",
    "airflow": "Airflow", "apacheairflow": "Airflow", "snowflake": "Snowflake", "dbt": "dbt",
    "bigquery": "BigQuery", "googlebigquery": "BigQuery", "salesforce": "Salesforce", "sap": "SAP",
    "communication": "Communication", "communicationskills": "Communication",
    "problemsolving": "Problem Solving", "stakeholdermanagement": "Stakeholder Management",
}

# Words that are not skills; the LLM sometimes returns them anyway.
NOT_SKILLS = {"", "experience", "degree", "bachelors", "bachelor", "masters", "fulltime", "parttime", "remote", "na", "none",
              # broad fields / the job itself: true for every posting, so they say nothing
              "ai", "artificialintelligence", "analytics", "dataanalytics", "dataanalysis", "datascience",
              "softwaredevelopment", "softwareengineering", "engineering", "technology", "it"}


def fold(skill: str) -> str:
    """Case/punctuation-insensitive key. Keeps + and # so C++ / C# survive."""
    s = skill.strip().lower()
    s = re.sub(r"\(.*?\)", "", s)          # "Power BI (Microsoft)" -> "power bi"
    s = re.sub(r"[^a-z0-9+#]", "", s)       # drop spaces, hyphens, dots, slashes
    return s


def canonical(skill: str) -> str | None:
    key = fold(skill)
    if key in NOT_SKILLS or len(key) > 40:
        return None
    if key in CANONICAL:
        return CANONICAL[key]
    if key.endswith("js") and key[:-2] in CANONICAL:  # "expressjs" style, if base known
        return CANONICAL[key[:-2]]
    return None  # unknown: caller keeps a cleaned version of the original spelling


def normalise_posting_skills(raw_skills: Iterable[str]) -> set[str]:
    """Raw LLM strings for ONE posting -> set of canonical names (so each counts once)."""
    out: set[str] = set()
    for raw in raw_skills:
        if not isinstance(raw, str):
            continue
        name = canonical(raw)
        if name is None:
            key = fold(raw)
            if key in NOT_SKILLS or len(key) > 40 or len(key) < 1:
                continue
            # unknown skill: tidy capitalisation of the original, merge by folded key later
            name = " ".join(raw.strip().split())
        out.add(name)
    return out


def count_skills(per_posting: dict[str, set[str]]) -> list[dict[str, Any]]:
    """{posting_id: {skills}} -> [{skill, n_postings, share, posting_ids}] sorted by count.

    Unknown spellings that fold to the same key ("Power Query" / "power-query")
    are merged and shown with their most common spelling.
    """
    by_key: dict[str, set[str]] = defaultdict(set)
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    for posting_id, skills in per_posting.items():
        for name in skills:
            key = fold(name)
            by_key[key].add(posting_id)
            spellings[key][name] += 1
    total = len(per_posting)
    rows = [
        {
            "skill": spellings[key].most_common(1)[0][0],
            "n_postings": len(ids),
            "share": round(len(ids) / total, 3) if total else 0.0,
            "posting_ids": sorted(ids),
        }
        for key, ids in by_key.items()
    ]
    rows.sort(key=lambda r: (-r["n_postings"], r["skill"].lower()))
    return rows


# Fallback when the LLM is unavailable: match known skills in the snippet text.
_KEYWORD_PATTERNS = {
    name: re.compile(r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])")
    for name in sorted(set(CANONICAL.values()))
    # skip names that are also everyday words and would give false matches
    if len(name) > 1 and name not in {"Go", "AI", "Communication", "Spring", "Statistics"}
}


def keyword_skills(text: str) -> set[str]:
    low = (text or "").lower()
    return {name for name, pattern in _KEYWORD_PATTERNS.items() if pattern.search(low)}

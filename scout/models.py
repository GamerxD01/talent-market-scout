"""Pydantic models. Every LLM output goes through one of these via
`with_structured_output`; nothing is parsed out of free text."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ------------------------------------------------------------------ intake / clarity
class ParsedRequest(BaseModel):
    """The hiring request broken into fields. Empty string = not stated."""

    role: str = Field(description="Job role as stated, e.g. 'Data Analyst'.")
    location: str = Field(default="", description="City, state or region as stated, e.g. 'Bangalore'.")
    country_code: str = Field(
        default="",
        description="2-letter Adzuna country code for the location: 'in' for India, 'us' for USA, 'gb' for UK. Empty if unknown.",
    )
    seniority: str = Field(default="", description="junior / mid / senior / lead, if stated.")
    work_mode: str = Field(default="", description="remote / hybrid / on-site, if stated.")
    currency: str = Field(default="", description="ISO currency code if stated or obvious from country, e.g. INR.")


class ClarityCheck(BaseModel):
    """Is the request specific enough to search for?"""

    is_clear: bool = Field(description="True if role and location are specific enough to search job postings.")
    ambiguities: list[str] = Field(default_factory=list, description="What is unclear, one short item each.")
    questions: list[str] = Field(
        default_factory=list, max_length=3, description="1-3 short questions for the user. Empty when is_clear is true."
    )
    parsed: ParsedRequest
    fallback_assumptions: list[str] = Field(
        default_factory=list,
        description="If we had to proceed without more answers, the assumptions you would make, "
        "one sentence each (e.g. 'Assuming software engineer, since it is the most common meaning').",
    )


# ------------------------------------------------------------------ search plan
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        min_length=1, max_length=5, description="Job titles to search, the main title first, e.g. ['Data Analyst', 'Business Data Analyst']."
    )
    country: str = Field(description="2-letter Adzuna country code, e.g. 'in' or 'us'.")
    where: str = Field(default="", description="Adzuna 'where' value: a city or state. Empty for the whole country.")
    max_days_old: int = Field(default=30, ge=1, le=365, description="Only postings newer than this many days.")
    target_postings: int = Field(default=150, ge=10, le=600, description="How many postings to aim for.")
    currency: str = Field(description="Currency salaries are reported in, e.g. INR or USD.")


class BroadenSuggestion(BaseModel):
    extra_title_variants: list[str] = Field(
        default_factory=list, max_length=3, description="Up to 3 additional, broader or adjacent job titles not already searched."
    )
    wider_where: str = Field(
        default="", description="A wider location than the current one (city -> state/region). Empty string = whole country."
    )


# ------------------------------------------------------------------ analysis (LLM part)
class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list, description="Concrete skills/tools named in the posting, short names.")


class SkillExtraction(BaseModel):
    items: list[PostingSkills]


class RelevanceVerdict(BaseModel):
    posting_id: str
    relevant: bool


class RelevanceBatch(BaseModel):
    verdicts: list[RelevanceVerdict]


# ------------------------------------------------------------------ the brief
class Insight(BaseModel):
    text: str
    confidence: Confidence
    n_postings: int = Field(description="How many postings this insight is computed from.")
    evidence_posting_ids: list[str] = Field(default_factory=list, description="Adzuna ids of supporting postings (sample).")


class SalaryBand(BaseModel):
    min: float | None = Field(description="25th percentile of disclosed annual pay; None if too little data.")
    max: float | None = Field(description="75th percentile of disclosed annual pay; None if too little data.")
    currency: str
    period: Literal["annual"] = "annual"


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = 0
    postings_analysed: int = 0
    broaden_retries_used: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


# ------------------------------------------------------------------ what the LLM writes for the brief
class InsightText(BaseModel):
    fact_id: str = Field(description="The id of the fact this sentence describes. Must be one of the given fact ids.")
    text: str = Field(description="One plain sentence a CSM can read to a client. Use only numbers from that fact.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location, using only the given facts.")
    insights: list[InsightText] = Field(description="One sentence per fact, in the order given.")
    recommended_title: str = Field(description="Best job title to advertise, chosen from the observed titles.")
    outlook_reason: str = Field(description="One line explaining the given hiring outlook from the given signals.")

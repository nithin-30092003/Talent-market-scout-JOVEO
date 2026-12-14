"""Pydantic models.

Two kinds:
  * LLM output schemas (ClarityAssessment, SearchPlan, BatchSkills, BriefDraft):
    the model is forced to return these via `with_structured_output`.
  * The final MarketBrief, assembled in Python from deterministic stats + the
    LLM's BriefDraft, so every number comes from code, not from the model.
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ----------------------------------------------------------------- LLM outputs
class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search for.")
    questions: list[str] = Field(default_factory=list,
                                 description="1-3 targeted questions if not clear; empty if clear.")
    role: str = Field(description="Best current interpretation of the job role, e.g. 'Software Engineer'.")
    where: Optional[str] = Field(default=None,
                                 description="City/region/state to search within the country, or null for whole country.")
    country_code: str = Field(description="Two-letter Adzuna country code, e.g. 'in', 'us', 'gb'.")
    assumptions: list[str] = Field(default_factory=list,
                                   description="Assumptions made to interpret the request.")

    @field_validator("questions")
    @classmethod
    def _max_three(cls, v: list[str]) -> list[str]:
        return [q for q in v if q.strip()][:3]


class SearchPlan(BaseModel):
    primary_title: str = Field(description="The main job title to search.")
    title_variants: list[str] = Field(description="1-3 close variants of the title (same job, different wording).")
    broader_titles: list[str] = Field(description="2-3 adjacent titles for a broadened search if results are thin.")
    country_code: str
    where: Optional[str] = Field(default=None, description="Location within the country, or null for whole country.")
    broader_where: Optional[str] = Field(default=None,
                                         description="Wider location for the last retry (e.g. the state), or null for whole country.")
    max_days_old: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=100, ge=10, le=400)


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(description="Skills, tools and frameworks explicitly mentioned. Empty if none.")


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class InsightDraft(BaseModel):
    fact_ids: list[str] = Field(description="IDs of the facts this insight is based on.")
    statement: str = Field(description="One-sentence finding. Use only numbers that appear in the cited facts.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="3-6 insights, each citing fact IDs.")
    suggested_job_title: str
    practical_recommendations: list[str] = Field(description="2-4 concrete hiring recommendations.")
    hiring_outlook: Outlook
    outlook_reason: str = Field(description="One line explaining the outlook, citing the evidence.")


# ----------------------------------------------------------------- final brief
class Insight(BaseModel):
    statement: str
    confidence: Confidence
    supporting_postings: int = Field(description="Number of postings behind this insight.")
    evidence: list[str] = Field(description="The computed facts this insight rests on.")


class SalaryBand(BaseModel):
    currency: str
    period: Literal["annual"] = "annual"
    low: float
    high: float
    basis: str


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band: Optional[SalaryBand] = None
    salary_band_note: Optional[str] = None
    top_skills: list[str]
    practical: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    search_attempts: int
    queries: list[dict]
    assumptions: list[str]
    errors: list[str]
    confidence_thresholds: str


class SourcePosting(BaseModel):
    id: Optional[str]
    title: Optional[str]
    employer: Optional[str]
    location: Optional[str]
    created: Optional[str]
    salary: Optional[str]
    url: Optional[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    demand: dict
    compensation: dict
    skills: dict
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    limitations: list[str]
    run_notes: RunNotes
    sources: list[SourcePosting]

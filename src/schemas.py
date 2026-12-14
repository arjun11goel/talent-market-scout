# Pydantic models.
# 1) Models the LLM must fill (structured output) -> HiringRequest, SearchPlan, BatchSkills, BriefDraft
# 2) The final MarketBrief that we save as JSON and render as Markdown

from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------------- Step 1 + 2: understand the request ----------------
class HiringRequest(BaseModel):
    role: str = Field(description="Job role, as specific as possible, e.g. 'Software Engineer'. Best guess if unclear.")
    location: str = Field(description="City or region, e.g. 'Bangalore' or 'Austin'. Use the whole state/country only if the user said so.")
    country_code: str = Field(description="Two-letter Adzuna country code in lowercase, e.g. 'in', 'us', 'gb'.")
    seniority: Optional[str] = Field(default=None, description="junior / mid / senior / lead, if mentioned")
    work_mode: Optional[str] = Field(default=None, description="remote / hybrid / on-site, if mentioned")
    currency: Optional[str] = Field(default=None, description="Currency code if the user mentioned one, e.g. 'INR'")
    is_clear: bool = Field(description="True if role AND location are specific enough to search")
    ambiguity_reasons: list[str] = Field(default_factory=list, description="Why the request is unclear (empty if clear)")
    questions: list[str] = Field(default_factory=list, description="1-3 short targeted questions to ask (empty if clear)")


# ---------------- Step 3: search plan ----------------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants employers use for this role")
    location: str = Field(description="Location string for the jobs API. Empty string means the whole country.")
    country_code: str = Field(description="Two-letter Adzuna country code, lowercase")
    max_days_old: int = Field(default=30, description="Only postings from the last N days")
    target_postings: int = Field(default=100, description="How many postings to try to collect")


# ---------------- Step 4: skills extracted from one batch ----------------
class PostingSkills(BaseModel):
    posting_id: str = Field(description="The id given in the input, e.g. 'p12'")
    skills: list[str] = Field(description="Skills / tools / technologies explicitly mentioned. Empty list if none.")


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


# ---------------- Step 5: what the LLM writes for the brief ----------------
class InsightDraft(BaseModel):
    dimension: Literal["Demand", "Compensation", "Skills", "Other"]
    finding: str = Field(description="One specific finding using only numbers from the STATS")
    postings_behind: int = Field(description="How many postings support this finding (copy from STATS)")


class OutlookDraft(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One line reason based on the STATS")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightDraft] = Field(description="3 to 6 insights covering demand, compensation and skills")
    recommended_job_title: str
    top_skills_to_lead: list[str] = Field(description="3-6 skills to lead the job description with, chosen from TOP SKILLS")
    hiring_outlook: OutlookDraft


# ---------------- Final brief (assembled in Python) ----------------
class Insight(BaseModel):
    dimension: str
    finding: str
    postings_behind: int
    confidence: Literal["High", "Medium", "Low"]


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_asked: list[QA]
    plan_review: str
    search_plan: dict
    fetch_attempts: int
    broadening_steps: list[str]
    postings_fetched_total: int
    postings_analysed: int
    assumptions: list[str]
    warnings: list[str]
    models_used: dict


class KeyNumbers(BaseModel):
    postings_analysed: int
    live_postings_reported_by_api: int
    unique_employers: int
    posted_last_7_days: int
    posted_last_30_days: int
    median_age_days: Optional[float]
    salary_currency: str
    salary_period: str
    salary_postings_used: int
    salary_median: Optional[int]
    salary_p25: Optional[int]
    salary_p75: Optional[int]
    pay_disclosure_pct: float
    api_estimated_salary_postings: int


class SkillCount(BaseModel):
    skill: str
    postings: int
    pct_of_postings: float


class EmployerCount(BaseModel):
    employer: str
    postings: int


class EvidencePosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created: str
    annual_salary: Optional[int]
    url: str


class MarketBrief(BaseModel):
    role: str
    location: str
    country_code: str
    generated_at: str
    summary: str
    key_numbers: KeyNumbers
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    top_skills: list[SkillCount]
    top_employers: list[EmployerCount]
    run_notes: RunNotes
    evidence: list[EvidencePosting]

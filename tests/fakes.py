# Fake LLM + fake Adzuna API, so the whole graph can be tested offline (no keys, no cost).

import json
import re
from langchain_core.messages import AIMessage

from src.schemas import (BatchSkills, BriefDraft, HiringRequest, InsightDraft, OutlookDraft,
                         PostingSkills, SearchPlan)


def fake_call_structured(prompt, schema, inputs, which="main"):
    if schema is HiringRequest:
        request = inputs["request"].lower()
        if "engineer, texas" in request and inputs["history"] == "none":
            return HiringRequest(role="Engineer", location="Texas", country_code="us", is_clear=False,
                                 ambiguity_reasons=["type of engineer", "state or city"],
                                 questions=["Which kind of engineer?", "Whole Texas or one city?"])
        if "engineer, texas" in request:
            return HiringRequest(role="Software Engineer", location="Austin", country_code="us", is_clear=True)
        if "vague" in request:
            return HiringRequest(role="Manager", location="", country_code="us", is_clear=False,
                                 questions=["Which manager?"])
        return HiringRequest(role="Data Analyst", location="Bangalore", country_code="in", is_clear=True)

    if schema is SearchPlan:
        return SearchPlan(title_variants=[inputs["role"], "Business " + inputs["role"]],
                          location=inputs["location"], country_code=inputs["country_code"],
                          max_days_old=30, target_postings=100)

    if schema is BatchSkills:
        ids = re.findall(r"\[(p\d+)\]", inputs["postings_text"])
        # Spelling variants on purpose, to test merging ("Postgres" + "PostgreSQL" = one skill)
        return BatchSkills(postings=[PostingSkills(posting_id=i, skills=["Postgres", "PostgreSQL", "sql", "Power-BI"])
                                     for i in ids])

    if schema is BriefDraft:
        return BriefDraft(
            summary="Test summary.",
            insights=[InsightDraft(dimension="Demand", finding="Many postings.", postings_behind=9999),
                      InsightDraft(dimension="Compensation", finding="Pay data.", postings_behind=12),
                      InsightDraft(dimension="Skills", finding="SQL leads.", postings_behind=3)],
            recommended_job_title="Data Analyst",
            top_skills_to_lead=["postgres", "Made Up Skill"],
            hiring_outlook=OutlookDraft(rating="Competitive", reason="Many employers."))
    raise ValueError(schema)


class FakeToolModel:
    """Acts like a model with bound tools: one search_jobs call per title variant in the plan."""
    def invoke(self, messages):
        plan = json.loads(messages[-1].content.split("Search plan:\n", 1)[1])
        return AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "args": {"title": t, "pages": 1}, "id": f"call_{i}"}
            for i, t in enumerate(plan["title_variants"])])


def fake_tool_models(tools):
    return [FakeToolModel()]


class FakeResponse:
    def __init__(self, status_code, data):
        self.status_code = status_code
        self._data = data
        self.text = str(data)

    def json(self):
        return self._data


def make_fake_get(per_page=50, total_pages=2):
    """Returns a fake requests.get producing `per_page` postings per page."""
    def fake_get(url, params=None, timeout=None):
        page = int(url.rstrip("/").split("/")[-1])
        title = params.get("title_only") or params.get("what")
        if page > total_pages:
            return FakeResponse(200, {"count": per_page * total_pages, "results": []})
        results = []
        for i in range(per_page):
            n = page * 1000 + i
            results.append({
                "id": f"{title}-{n}", "title": f"Senior {title}", "company": {"display_name": f"Company {i % 12}"},
                "location": {"display_name": f"Area {n}"}, "created": "2026-12-10T10:00:00Z",
                "description": "We need SQL, Python and Power BI skills.",
                "salary_min": 500000 + i * 1000, "salary_max": 700000 + i * 1000,
                "salary_is_predicted": "1" if i % 5 == 0 else "0", "redirect_url": "https://example.com",
            })
        return FakeResponse(200, {"count": per_page * total_pages, "results": results})
    return fake_get

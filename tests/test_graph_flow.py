# End-to-end tests of the whole graph with a fake LLM and fake jobs API (offline, free).

import json
import os
import uuid

import pytest
from langgraph.types import Command

from src import nodes, tools
from src.graph import build_graph, get_pending_interrupt
from tests import fakes


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("ADZUNA_APP_ID", "test")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(nodes, "call_structured", fakes.fake_call_structured)
    monkeypatch.setattr(nodes, "tool_models", fakes.fake_tool_models)
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    monkeypatch.setattr(nodes.settings, "OUTPUT_DIR", str(tmp_path))
    return build_graph()


def new_config(user="tester"):
    return {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": user}}


def test_clear_request_goes_straight_through(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=50, total_pages=2))
    cfg = new_config()
    result = app.invoke({"raw_request": "Data Analyst, Bangalore", "review_plan_enabled": False}, cfg)

    assert get_pending_interrupt(app, cfg) is None          # no pause
    brief = result["brief"]
    assert brief["run_notes"]["questions_asked"] == []
    assert brief["key_numbers"]["postings_analysed"] == 100
    # skills merged: Postgres + PostgreSQL counted once per posting
    skills = {s["skill"]: s["postings"] for s in brief["top_skills"]}
    assert skills["PostgreSQL"] == 100
    assert skills["Power BI"] == 100
    # confidence set by code: 9999 is clamped to 100 -> High; 12 -> Medium; 3 -> Low
    assert [i["confidence"] for i in brief["insights"]] == ["High", "Medium", "Low"]
    # made-up skill from the LLM is removed
    assert "Made Up Skill" not in brief["recommendations"]["top_skills"]
    # Adzuna-estimated salaries excluded (1 in 5)
    assert brief["key_numbers"]["api_estimated_salary_postings"] == 20
    assert brief["key_numbers"]["salary_postings_used"] == 80
    assert brief["key_numbers"]["salary_currency"] == "INR"
    assert os.path.exists(os.path.join(result["output_dir"], "brief.json"))
    assert "Hiring outlook" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=50, total_pages=2))
    cfg = new_config()
    app.invoke({"raw_request": "Engineer, Texas", "review_plan_enabled": True}, cfg)

    pending = get_pending_interrupt(app, cfg)
    assert pending["type"] == "clarify"
    assert len(pending["questions"]) == 2

    app.invoke(Command(resume=["Software engineer", "Austin"]), cfg)   # resume pause #1
    pending = get_pending_interrupt(app, cfg)
    assert pending["type"] == "plan_review"                             # pause #2

    result = app.invoke(Command(resume={"action": "edit", "plan": {"max_days_old": 14}}), cfg)
    assert get_pending_interrupt(app, cfg) is None
    assert result["search_plan"]["max_days_old"] == 14
    assert result["role"] == "Software Engineer"
    assert result["brief"]["key_numbers"]["salary_currency"] == "USD"
    qa = result["brief"]["run_notes"]["questions_asked"]
    assert qa[0]["answer"] == "Software engineer" and qa[1]["answer"] == "Austin"
    assert "edited by user" in result["brief"]["run_notes"]["plan_review"]


def test_few_postings_broadens_twice_then_continues(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=3, total_pages=1))
    cfg = new_config()
    result = app.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    assert result["fetch_attempts"] == 3                 # 1 fetch + 2 retries, no more
    assert len(result["broadening_steps"]) == 2
    assert any("directional" in w for w in result["brief"]["run_notes"]["warnings"])


def test_large_volume_is_batched(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=50, total_pages=3))
    monkeypatch.setattr(fakes.FakeToolModel, "invoke", lambda self, m: fakes.AIMessage(content="", tool_calls=[
        {"name": "search_jobs", "args": {"title": t, "pages": 3}, "id": str(i)}
        for i, t in enumerate(["Data Analyst", "Business Data Analyst"])]))
    cfg = new_config()
    result = app.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    n = result["brief"]["key_numbers"]["postings_analysed"]
    assert n > 200
    assert len(result["batch_results"]) == -(-n // 25)    # ceil(n / 25) batches, merged


def test_api_errors_do_not_crash(app, monkeypatch):
    def broken_get(url, params=None, timeout=None):
        raise tools.requests.exceptions.Timeout()
    monkeypatch.setattr(tools.requests, "get", broken_get)
    cfg = new_config()
    result = app.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    assert result["brief"]["key_numbers"]["postings_analysed"] == 0
    assert result["brief"]["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")
    assert any("timeout" in w for w in result["brief"]["run_notes"]["warnings"])


def test_memory_remembers_currency_across_runs(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=50, total_pages=1))
    original = fakes.fake_call_structured

    def with_currency(prompt, schema, inputs, which="main"):
        out = original(prompt, schema, inputs, which)
        if schema.__name__ == "HiringRequest" and "in usd" in inputs["request"].lower():
            out.currency = "USD"
        return out
    monkeypatch.setattr(nodes, "call_structured", with_currency)

    app.invoke({"raw_request": "Data Analyst, Bangalore, in USD"}, new_config(user="arjun"))
    result = app.invoke({"raw_request": "Data Analyst, Bangalore"}, new_config(user="arjun"))  # new thread
    assert any("saved preference" in a for a in result["assumptions"])


def test_llm_failure_asks_instead_of_guessing(app, monkeypatch):
    def broken_llm(prompt, schema, inputs, which="main"):
        raise RuntimeError("model not found")
    monkeypatch.setattr(nodes, "call_structured", broken_llm)
    cfg = new_config()
    app.invoke({"raw_request": "Engineer, Hyderabad"}, cfg)
    pending = get_pending_interrupt(app, cfg)
    assert pending["type"] == "clarify"          # no silent guess of country "us"


def test_titles_the_model_skips_are_still_searched(app, monkeypatch):
    monkeypatch.setattr(tools.requests, "get", fakes.make_fake_get(per_page=50, total_pages=1))
    monkeypatch.setattr(fakes.FakeToolModel, "invoke", lambda self, m: fakes.AIMessage(content="", tool_calls=[
        {"name": "search_jobs", "args": {"title": "Data Analyst", "pages": 1}, "id": "only_one"}]))
    result = app.invoke({"raw_request": "Data Analyst, Bangalore"}, new_config())
    assert any("added 1 title(s) the model skipped" in step for step in result["trace"])
    assert result["brief"]["key_numbers"]["postings_analysed"] == 100

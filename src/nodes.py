# One function per graph node. Each node reads the state and returns ONLY the fields it changes.
# Routing functions (the two decisions) are at the bottom.

import json
import os
import re
from collections import Counter
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from src import config as settings
from src.analysis import (confidence_for, count_skills, dedupe, demand_stats, is_relevant,
                          keyword_skills, normalize_skill, posting_salary, salary_stats,
                          SENIORITY_WORDS)
from src.llm import call_structured, models_used, tool_models
from src.prompts import BRIEF_PROMPT, FETCH_SYSTEM, INTAKE_PROMPT, PLAN_PROMPT, SKILLS_PROMPT
from src.report import render_markdown, render_run_log
from src.schemas import (BatchSkills, BriefDraft, EmployerCount, EvidencePosting, HiringOutlook,
                         HiringRequest, Insight, InsightDraft, KeyNumbers, MarketBrief, OutlookDraft,
                         QA, Recommendations, RunNotes, SearchPlan, SkillCount)
from src.tools import search_jobs


def get_user_id(runnable_config):
    return (runnable_config or {}).get("configurable", {}).get("user_id", "default")


def format_history(history):
    if not history:
        return "none"
    return "\n".join(f"Q: {h['question']}\nA: {h['answer']}" for h in history)


# =====================================================================
# STEP 1: intake (also re-runs after each clarification round)
# =====================================================================
def intake(state, config, *, store):
    raw = state["raw_request"]
    history = state.get("clarification_history", [])
    rounds = state.get("clarify_rounds", 0)
    assumptions = list(state.get("assumptions", []))

    # Long-term memory (LangGraph Store): load this user's saved preferences
    saved = store.get(("preferences", get_user_id(config)), "settings")
    preferences = saved.value if saved else {}

    try:
        req = call_structured(INTAKE_PROMPT, HiringRequest, {
            "request": raw,
            "history": format_history(history),
            "preferences": json.dumps(preferences) if preferences else "none",
        })
    except Exception as error:
        # LLM completely failed: simple "role, location" split so the run can continue
        # LLM failed: split "role, location" but do NOT guess the country -> ask the user instead
        parts = [p.strip() for p in raw.split(",")]
        req = HiringRequest(role=parts[0], location=parts[1] if len(parts) > 1 else "",
                            country_code="", is_clear=False,
                            questions=["Which exact job role do you mean?",
                                       "Which city and country should I search?"])
        assumptions.append(f"Intake LLM failed ({type(error).__name__}: {str(error)[:80]}); "
                           f"used a simple fallback. Check the model names with: python main.py --check")

    country = (req.country_code or "").lower().strip()
    questions = [q for q in req.questions if q.strip()][:3]
    is_clear = req.is_clear and bool(req.role.strip()) and bool(req.location.strip())

    # Code checks on top of the LLM decision
    if country not in settings.COUNTRY_CURRENCY:
        is_clear = False
        questions = (questions + ["Which country is this role in? (e.g. India, US, UK)"])[:3]
    if not is_clear and not questions:
        questions = ["Which exact job role do you mean?", "Which city or region should I search?"]
    if is_clear:
        questions = []

    # Vague even after the maximum rounds -> continue with best guess and say so
    if not is_clear and rounds >= settings.MAX_CLARIFY_ROUNDS:
        if country not in settings.COUNTRY_CURRENCY:
            country = preferences.get("country_code", "us")
        assumptions.append(f"Request still unclear after {rounds} rounds of questions; continued with "
                           f"best guess: '{req.role}' in '{req.location}' ({country}).")

    # Currency: postings are in the local currency; we remember the user's preferred currency
    local_currency = settings.COUNTRY_CURRENCY.get(country, "USD")
    preferred = (req.currency or preferences.get("currency") or "").upper() or None
    if preferred and preferred != local_currency:
        assumptions.append(f"Salaries are reported in {local_currency} (the currency of the postings). "
                           f"Your preferred currency {preferred} was noted, but no FX conversion is applied.")
    if preferences.get("currency") and not req.currency:
        assumptions.append(f"Loaded saved preference from memory: currency = {preferences['currency']}.")

    decision = "clear -> plan the search" if is_clear else f"unclear -> ask {len(questions)} question(s)"
    if not is_clear and rounds >= settings.MAX_CLARIFY_ROUNDS:
        decision = "still unclear, max rounds reached -> continue with best guess"

    return {
        "role": req.role.strip(),
        "location": req.location.strip(),
        "country_code": country,
        "seniority": req.seniority or "",
        "work_mode": req.work_mode or "",
        "currency": local_currency,
        "preferred_currency": preferred or "",
        "is_clear": is_clear,
        "pending_questions": questions,
        "assumptions": list(dict.fromkeys(assumptions)),   # remove duplicates, keep order
        "trace": [f"intake: role='{req.role}', location='{req.location}', country='{country}' | {decision}"],
    }


# =====================================================================
# STEP 2: clarify (HUMAN-IN-THE-LOOP pause #1)
# =====================================================================
def clarify(state):
    questions = state["pending_questions"]
    rounds = state.get("clarify_rounds", 0)

    # The graph STOPS here. The checkpointer saves the state. The UI/CLI shows the questions.
    # It continues when someone calls graph.invoke(Command(resume=answers), same thread_id).
    answer = interrupt({"type": "clarify", "round": rounds + 1, "questions": questions})

    # The answer can be a list (one per question), a dict {"answers": [...]}, or one string
    if isinstance(answer, dict):
        answer = answer.get("answers", answer.get("answer", ""))
    history = list(state.get("clarification_history", []))
    if isinstance(answer, list):
        for i, question in enumerate(questions):
            text = str(answer[i]).strip() if i < len(answer) else ""
            history.append({"question": question, "answer": text or "(no answer)"})
    else:
        history.append({"question": " / ".join(questions), "answer": str(answer).strip() or "(no answer)"})

    return {
        "clarification_history": history,
        "clarify_rounds": rounds + 1,
        "trace": [f"clarify: paused, asked {len(questions)} question(s), resumed with the user's answers"],
    }


# =====================================================================
# STEP 3a: plan the search
# =====================================================================
def clean_plan(plan, state):
    """Code rules on top of the LLM plan, so the plan is always valid."""
    variants = [state["role"]] + list(plan.get("title_variants", []))
    seen, unique = set(), []
    for title in variants:
        key = title.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(title.strip())
    plan["title_variants"] = unique[:4]
    plan["country_code"] = state["country_code"]
    plan["location"] = (plan.get("location") or "").strip()
    plan["max_days_old"] = max(7, min(int(plan.get("max_days_old") or 30), 90))
    plan["target_postings"] = max(25, min(int(plan.get("target_postings") or settings.DEFAULT_TARGET), settings.MAX_TARGET))
    plan.setdefault("search_in", "title")
    return plan


def plan_search(state):
    try:
        plan = call_structured(PLAN_PROMPT, SearchPlan, {
            "role": state["role"],
            "seniority": state.get("seniority") or "not given",
            "work_mode": state.get("work_mode") or "not given",
            "location": state["location"],
            "country_code": state["country_code"],
        }).model_dump()
        note = "LLM plan"
    except Exception as error:
        plan = {"title_variants": [state["role"]], "location": state["location"],
                "max_days_old": 30, "target_postings": settings.DEFAULT_TARGET}
        note = f"default plan (LLM failed: {type(error).__name__})"

    plan = clean_plan(plan, state)
    return {"search_plan": plan,
            "trace": [f"plan_search ({note}): titles={plan['title_variants']}, location='{plan['location']}', "
                      f"last {plan['max_days_old']} days, target {plan['target_postings']} postings"]}


# =====================================================================
# STEP 3b: review the plan (HUMAN-IN-THE-LOOP pause #2, optional)
# =====================================================================
def review_plan(state):
    plan = dict(state["search_plan"])
    if not state.get("review_plan_enabled", False):
        return {"plan_review_note": "not reviewed (plan review turned off)",
                "trace": ["review_plan: skipped (turned off)"]}

    decision = interrupt({"type": "plan_review", "plan": plan})

    if isinstance(decision, dict) and decision.get("action") == "edit":
        edits = decision.get("plan", {})
        changed = [k for k in ("title_variants", "location", "max_days_old", "target_postings")
                   if k in edits and edits[k] != plan.get(k)]
        plan.update({k: edits[k] for k in changed})
        plan = clean_plan(plan, state)
        note = f"edited by user (changed: {', '.join(changed) or 'nothing'})"
    else:
        note = "approved by user"
    return {"search_plan": plan, "plan_review_note": note, "trace": [f"review_plan: paused, plan {note}"]}


# =====================================================================
# STEP 3c: fetch postings with TOOL CALLING
# =====================================================================
def fetch_postings(state):
    plan = state["search_plan"]
    attempt = state.get("fetch_attempts", 0) + 1
    errors = list(state.get("fetch_errors", []))
    notes = []

    # 1) The model decides how to use the tool (which titles, how many pages)
    messages = [SystemMessage(content=FETCH_SYSTEM),
                HumanMessage(content="Search plan:\n" + json.dumps(plan, indent=2))]
    tool_calls = []
    for model in tool_models([search_jobs]):          # Groq first, Gemini as fallback
        try:
            response = model.invoke(messages)
            tool_calls = [c for c in response.tool_calls if c["name"] == "search_jobs"]
            if tool_calls:
                break
        except Exception as error:
            errors.append(f"tool-calling model error: {type(error).__name__}")

    if not tool_calls:   # model did not call the tool -> call it ourselves from the plan
        notes.append("model made no tool call; used the plan directly")
        tool_calls = [{"name": "search_jobs", "args": {"title": t, "pages": 1}} for t in plan["title_variants"]]
    else:
        # The model chose pages; make sure every approved title variant is searched at least once
        called = {str(c["args"].get("title", "")).strip().lower() for c in tool_calls}
        missing = [t for t in plan["title_variants"] if t.strip().lower() not in called]
        if missing:
            notes.append(f"added {len(missing)} title(s) the model skipped")
            tool_calls += [{"name": "search_jobs", "args": {"title": t, "pages": 1}} for t in missing]

    # 2) Run the tool calls. The plan values (location, country, dates) always win,
    #    so the search never drifts away from what the user approved.
    raw_postings, total_available = [], state.get("total_available", 0)
    titles_called = []
    for call in tool_calls[:settings.MAX_TOOL_CALLS]:
        args = {
            "title": call["args"].get("title") or plan["title_variants"][0],
            "location": plan["location"],
            "country_code": plan["country_code"],
            "max_days_old": plan["max_days_old"],
            "pages": call["args"].get("pages", 1),
            "search_in": plan.get("search_in", "title"),
        }
        titles_called.append(f"{args['title']} x{args['pages']}p")
        result = search_jobs.invoke(args)
        raw_postings.extend(result["postings"])
        total_available = max(total_available, result["total_count"])
        if result["error"]:
            errors.append(f"search '{args['title']}': {result['error']}")

    # 3) Keep only relevant postings, merge with earlier attempts, remove duplicates
    relevant = [p for p in raw_postings if is_relevant(p["title"], plan["title_variants"])]
    postings = dedupe(list(state.get("postings", [])) + relevant)[:settings.MAX_TARGET + 100]
    for i, p in enumerate(postings):
        p["pid"] = f"p{i + 1}"     # short ids for the LLM batches

    return {
        "fetch_attempts": attempt,
        "postings": postings,
        "postings_fetched_total": state.get("postings_fetched_total", 0) + len(raw_postings),
        "total_available": total_available,
        "fetch_errors": errors,
        "trace": [f"fetch_postings attempt {attempt}: {len(titles_called)} tool call(s) {titles_called}; "
                  f"{len(raw_postings)} raw, {len(relevant)} relevant -> {len(postings)} unique total"
                  + (f" ({'; '.join(notes)})" if notes else "")],
    }


# =====================================================================
# STEP 3d: broaden the search (only when there are too few postings)
# =====================================================================
def broaden_search(state):
    plan = dict(state["search_plan"])
    attempt = state["fetch_attempts"]          # 1 -> first broadening, 2 -> second
    steps = list(state.get("broadening_steps", []))

    if attempt == 1:
        # Broaden 1: older postings + simpler titles (drop seniority words)
        plan["max_days_old"] = max(plan["max_days_old"], 60)
        simple = []
        for title in plan["title_variants"]:
            words = [w for w in title.split() if w.lower().strip(".") not in SENIORITY_WORDS]
            simple.append(" ".join(words) or title)
        plan["title_variants"] = list(dict.fromkeys(plan["title_variants"] + simple))[:4]
        step = "Broaden 1: date range -> last 60 days, titles without seniority words"
    else:
        # Broaden 2: whole country + search the full text, not only titles
        plan["max_days_old"] = 90
        plan["search_in"] = "anywhere"
        if plan["location"]:
            step = f"Broaden 2: location '{plan['location']}' -> whole country, last 90 days, search full text"
            plan["location"] = ""
        else:
            step = "Broaden 2: last 90 days, search full text"
    steps.append(step)
    return {"search_plan": plan, "broadening_steps": steps,
            "trace": [f"broaden_search: only {len(state.get('postings', []))} postings -> {step}"]}


# =====================================================================
# STEP 4a: split into batches  ->  4b: analyse each batch in parallel (Send API)
# =====================================================================
def make_batches(postings):
    size = settings.BATCH_SIZE
    return [postings[i:i + size] for i in range(0, len(postings), size)]


def prepare_batches(state):
    postings = state.get("postings", [])
    batches = make_batches(postings)
    return {"trace": [f"prepare_batches: {len(postings)} postings -> {len(batches)} batch(es) of up to "
                      f"{settings.BATCH_SIZE}, analysed in parallel"]}


def analyse_batch(payload):
    """Runs once per batch, in parallel. `payload` comes from Send(), not the full state."""
    batch = payload["postings"]
    valid_ids = {p["pid"] for p in batch}
    postings_text = "\n".join(f"[{p['pid']}] {p['title']} | {p['description'][:300]}" for p in batch)

    error = ""
    try:
        result = call_structured(SKILLS_PROMPT, BatchSkills,
                                 {"role": payload["role"], "postings_text": postings_text}, which="batch")
        skills = {ps.posting_id: ps.skills for ps in result.postings if ps.posting_id in valid_ids}
        method = "llm"
    except Exception as e:
        skills, method, error = {}, "keyword_fallback", f"{type(e).__name__}: {str(e)[:100]}"

    # Any posting the LLM skipped -> simple keyword matching, so no posting is lost
    missed = [p for p in batch if p["pid"] not in skills]
    for p in missed:
        skills[p["pid"]] = keyword_skills(p["title"] + " " + p["description"])

    return {
        "batch_results": [{"batch_id": payload["batch_id"], "method": method, "skills": skills,
                           "keyword_filled": len(missed), "error": error}],
        "trace": [f"analyse_batch {payload['batch_id']}: {len(batch)} postings via {method}"
                  + (f", {len(missed)} filled by keyword fallback" if missed else "")
                  + (f" (LLM error: {error})" if error else "")],
    }


# =====================================================================
# STEP 4c: merge all batch results + compute every number in Python
# =====================================================================
def merge_results(state):
    postings = state.get("postings", [])
    skills_by_posting = {}
    methods = Counter()
    for result in state.get("batch_results", []):
        skills_by_posting.update(result["skills"])
        methods[result["method"]] += 1

    salary = salary_stats(postings, state["currency"])
    demand = demand_stats(postings, state.get("total_available", 0))
    skills = count_skills(skills_by_posting, len(postings))

    warnings = []
    if len(postings) < settings.MIN_POSTINGS:
        warnings.append(f"Only {len(postings)} relevant postings found after {state.get('fetch_attempts', 1) - 1} "
                        f"broadening step(s); treat insights as directional.")
    if salary["n"] < settings.MEDIUM_CONFIDENCE_MIN:
        warnings.append(f"Only {salary['n']} postings disclose pay; the salary range is thin evidence.")
    if salary["predicted_count"]:
        warnings.append(f"{salary['predicted_count']} postings only had an Adzuna-estimated salary; "
                        f"these were excluded from pay figures.")
    for period, n in salary["converted_counts"].items():
        warnings.append(f"{n} salaries looked {period} and were converted to annual.")
    if methods.get("keyword_fallback"):
        warnings.append(f"{methods['keyword_fallback']} batch(es) used keyword matching because the LLM failed.")
    if any("whole country" in s for s in state.get("broadening_steps", [])):
        warnings.append("Search was broadened to the whole country, so some postings are outside the requested location.")
    for error in state.get("fetch_errors", [])[:3]:
        warnings.append(f"Jobs API issue handled: {error}")

    stats = {"demand": demand, "salary": salary, "skills": skills,
             "batches": dict(methods), "warnings": warnings}
    return {"stats": stats,
            "trace": [f"merge_results: {len(postings)} postings, {salary['n']} with pay, "
                      f"{len(skills)} top skills, {len(warnings)} warning(s)"]}


# =====================================================================
# STEP 5: write the brief (structured output) + assemble the final MarketBrief
# =====================================================================
def money(value, currency):
    return f"{currency} {value:,}" if value is not None else "n/a"


def stats_text(stats):
    d, s = stats["demand"], stats["salary"]
    employers = ", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"][:5]) or "none"
    return (f"Postings analysed: {d['postings_analysed']}\n"
            f"Total live postings reported by the jobs API: {d['total_available']}\n"
            f"Unique employers: {d['unique_employers']}\n"
            f"Posted in last 7 days: {d['last_7_days']} | last 30 days: {d['last_30_days']} | "
            f"median age: {d['median_age_days']} days\n"
            f"Top employers: {employers}\n"
            f"Salary postings used: {s['n']} (pay disclosed in {s['disclosure_pct']}% of postings)\n"
            f"Salary median: {money(s['median'], s['currency'])} per year | middle 50%: "
            f"{money(s['p25'], s['currency'])} - {money(s['p75'], s['currency'])}")


def fallback_draft(state, stats):
    """Used when there is no data or the LLM fails: a simple brief built only from the numbers."""
    d, s, skills = stats["demand"], stats["salary"], stats["skills"]
    n = d["postings_analysed"]
    if n == 0:
        outlook = OutlookDraft(rating="Hard to fill", reason="No live postings found; directional only, likely a niche role or location.")
    elif n >= 50 and d["unique_employers"] >= 20:
        outlook = OutlookDraft(rating="Competitive", reason=f"{n} postings from {d['unique_employers']} employers are chasing this profile.")
    elif n < settings.MIN_POSTINGS:
        outlook = OutlookDraft(rating="Hard to fill", reason=f"Only {n} postings found, suggesting a niche, specialised profile.")
    else:
        outlook = OutlookDraft(rating="Favourable", reason=f"Moderate demand ({n} postings) with standard pay levels.")
    insights = [InsightDraft(dimension="Demand", finding=f"{n} relevant postings from {d['unique_employers']} employers; "
                             f"{d['last_7_days']} posted in the last 7 days.", postings_behind=n),
                InsightDraft(dimension="Compensation", finding=f"Median pay {money(s['median'], s['currency'])} per year "
                             f"from {s['n']} postings that disclose pay.", postings_behind=s["n"])]
    if skills:
        top = skills[0]
        insights.append(InsightDraft(dimension="Skills", finding=f"{top['skill']} is the most requested skill "
                                     f"({top['postings']} postings).", postings_behind=top["postings"]))
    return BriefDraft(
        summary=f"Found {n} relevant postings for {state['role']} in {state['location']}. "
                + ("Data is thin, so treat this brief as directional." if n < settings.MIN_POSTINGS else ""),
        insights=insights,
        recommended_job_title=state["role"],
        top_skills_to_lead=[x["skill"] for x in skills[:5]],
        hiring_outlook=outlook,
    )


def write_brief(state):
    stats = state["stats"]
    warnings = list(stats["warnings"])
    if stats["demand"]["postings_analysed"] == 0:
        draft = fallback_draft(state, stats)
        note = "template brief (no postings)"
    else:
        skills_text = "\n".join(f"- {s['skill']}: {s['postings']} postings ({s['pct_of_postings']}%)"
                                for s in stats["skills"]) or "none"
        try:
            draft = call_structured(BRIEF_PROMPT, BriefDraft, {
                "role": state["role"], "location": state["location"], "stats": stats_text(stats),
                "skills": skills_text, "titles": ", ".join(state["search_plan"]["title_variants"]),
                "warnings": "; ".join(warnings) or "none",
            })
            note = "LLM structured output"
        except Exception as error:
            draft = fallback_draft(state, stats)
            warnings.append(f"Brief LLM failed ({type(error).__name__}); used a template brief from the numbers.")
            note = "template brief (LLM failed)"

    brief = assemble_brief(state, stats, draft, warnings)
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief),
            "trace": [f"write_brief: {note}, outlook = {brief.hiring_outlook.rating}"]}


def assemble_brief(state, stats, draft, warnings):
    """Python turns the LLM draft into the final brief. Numbers and confidence tags are set by code."""
    d, s = stats["demand"], stats["salary"]
    n = d["postings_analysed"]

    # Confidence tags: set by our thresholds, not by the LLM
    insights = []
    for item in draft.insights:
        behind = max(0, min(int(item.postings_behind), n))
        insights.append(Insight(dimension=item.dimension, finding=item.finding,
                                postings_behind=behind, confidence=confidence_for(behind)))

    # Skills to lead with must come from our computed top skills
    computed = [x["skill"] for x in stats["skills"]]
    chosen = [normalize_skill(x) for x in draft.top_skills_to_lead]
    top_skills = [x for x in dict.fromkeys(chosen) if x in computed]
    for x in computed:
        if len(top_skills) >= 5:
            break
        if x not in top_skills:
            top_skills.append(x)

    if s["n"] >= 2:
        band = (f"{money(s['p25'], s['currency'])} - {money(s['p75'], s['currency'])} per year "
                f"(middle 50% of {s['n']} postings that disclose pay; median {money(s['median'], s['currency'])})")
    elif s["n"] == 1:
        band = f"{money(s['median'], s['currency'])} per year (only 1 posting discloses pay)"
    else:
        band = "Not enough disclosed salary data to recommend a band"

    history = state.get("clarification_history", [])
    run_notes = RunNotes(
        questions_asked=[QA(**h) for h in history],
        plan_review=state.get("plan_review_note", ""),
        search_plan=state["search_plan"],
        fetch_attempts=state.get("fetch_attempts", 0),
        broadening_steps=state.get("broadening_steps", []),
        postings_fetched_total=state.get("postings_fetched_total", 0),
        postings_analysed=n,
        assumptions=state.get("assumptions", []),
        warnings=warnings,
        models_used=models_used(),
    )

    evidence = []
    for p in state.get("postings", []):
        annual, _ = posting_salary(p, state["currency"])
        evidence.append(EvidencePosting(id=p["id"], title=p["title"], company=p["company"],
                                        location=p["location"], created=p["created"][:10],
                                        annual_salary=int(annual) if annual else None, url=p["url"]))

    return MarketBrief(
        role=state["role"],
        location=state["location"],
        country_code=state["country_code"],
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        summary=draft.summary,
        key_numbers=KeyNumbers(
            postings_analysed=n, live_postings_reported_by_api=d["total_available"],
            unique_employers=d["unique_employers"], posted_last_7_days=d["last_7_days"],
            posted_last_30_days=d["last_30_days"], median_age_days=d["median_age_days"],
            salary_currency=s["currency"], salary_period=s["period"], salary_postings_used=s["n"],
            salary_median=s["median"], salary_p25=s["p25"], salary_p75=s["p75"],
            pay_disclosure_pct=s["disclosure_pct"], api_estimated_salary_postings=s["predicted_count"]),
        insights=insights,
        recommendations=Recommendations(job_title=draft.recommended_job_title, salary_band=band, top_skills=top_skills),
        hiring_outlook=HiringOutlook(rating=draft.hiring_outlook.rating, reason=draft.hiring_outlook.reason),
        top_skills=[SkillCount(**x) for x in stats["skills"]],
        top_employers=[EmployerCount(**x) for x in d["top_employers"]],
        run_notes=run_notes,
        evidence=evidence,
    )


# =====================================================================
# Save files + remember preferences (LangGraph Store = long-term memory)
# =====================================================================
def save_outputs(state, config, *, store):
    slug = re.sub(r"[^a-z0-9]+", "_", f"{state['role']} {state['location']}".lower()).strip("_")[:40]
    folder = os.path.join(settings.OUTPUT_DIR, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{slug}")
    os.makedirs(folder, exist_ok=True)

    with open(os.path.join(folder, "brief.json"), "w", encoding="utf-8") as f:
        json.dump(state["brief"], f, indent=2, ensure_ascii=False)
    with open(os.path.join(folder, "brief.md"), "w", encoding="utf-8") as f:
        f.write(state["brief_markdown"])
    with open(os.path.join(folder, "run_log.md"), "w", encoding="utf-8") as f:
        f.write(render_run_log(state))

    # Remember preferences across runs (same user_id, any thread)
    user_id = get_user_id(config)
    saved = store.get(("preferences", user_id), "settings")
    preferences = dict(saved.value) if saved else {}
    if state.get("preferred_currency"):
        preferences["currency"] = state["preferred_currency"]
    preferences["country_code"] = state["country_code"]
    preferences["last_role"] = state["role"]
    store.put(("preferences", user_id), "settings", preferences)

    return {"output_dir": folder, "trace": [f"save_outputs: saved to {folder}; memory updated {preferences}"]}


# =====================================================================
# ROUTING (the two decisions) - used by conditional edges in graph.py
# =====================================================================
def route_after_intake(state):
    """Decision 1: Request clear? -> plan. Not clear -> pause and ask (max rounds)."""
    if state.get("is_clear"):
        return "plan_search"
    if state.get("clarify_rounds", 0) >= settings.MAX_CLARIFY_ROUNDS:
        return "plan_search"
    return "clarify"


def route_after_fetch(state):
    """Decision 2: Enough postings? -> analyse. Too few -> broaden + fetch again (max 2 retries)."""
    if len(state.get("postings", [])) >= settings.MIN_POSTINGS:
        return "prepare_batches"
    if state.get("fetch_attempts", 0) > settings.MAX_FETCH_RETRIES:
        return "prepare_batches"       # retries used up: continue with what we have
    return "broaden_search"


def route_to_batches(state):
    """Fan out: one Send per batch -> analyse_batch runs in parallel. No postings -> skip to merge."""
    batches = make_batches(state.get("postings", []))
    if not batches:
        return "merge_results"
    return [Send("analyse_batch", {"batch_id": i + 1, "postings": batch, "role": state["role"]})
            for i, batch in enumerate(batches)]

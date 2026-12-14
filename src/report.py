# Turn the MarketBrief (Pydantic) into readable Markdown, and write a run log for the samples.

def fmt_money(value, currency):
    return f"{currency} {value:,}" if value is not None else "n/a"


def render_markdown(brief):
    k = brief.key_numbers
    cur = k.salary_currency
    lines = [
        f"# Talent Market Brief: {brief.role}, {brief.location}",
        f"_Generated {brief.generated_at} · country `{brief.country_code}` · "
        f"{k.postings_analysed} postings analysed_",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring outlook: **{brief.hiring_outlook.rating}**",
        brief.hiring_outlook.reason,
        "",
        "## Key numbers",
        "| Metric | Value |",
        "|---|---|",
        f"| Relevant postings analysed | {k.postings_analysed} |",
        f"| Live postings reported by the jobs API | {k.live_postings_reported_by_api} |",
        f"| Unique employers | {k.unique_employers} |",
        f"| Posted in last 7 / 30 days | {k.posted_last_7_days} / {k.posted_last_30_days} |",
        f"| Median posting age | {k.median_age_days if k.median_age_days is not None else 'n/a'} days |",
        f"| Median salary ({k.salary_period}) | {fmt_money(k.salary_median, cur)} |",
        f"| Middle 50% salary | {fmt_money(k.salary_p25, cur)} – {fmt_money(k.salary_p75, cur)} |",
        f"| Postings disclosing pay | {k.salary_postings_used} ({k.pay_disclosure_pct}%) |",
        f"| Adzuna-estimated salaries (excluded) | {k.api_estimated_salary_postings} |",
        "",
        "## Insights",
        "| # | Area | Finding | Postings | Confidence |",
        "|---|---|---|---|---|",
    ]
    for i, ins in enumerate(brief.insights, 1):
        lines.append(f"| {i} | {ins.dimension} | {ins.finding} | {ins.postings_behind} | **{ins.confidence}** |")
    lines += [
        "",
        "_Confidence: High = 30+ postings behind the finding, Medium = 10–29, Low = under 10._",
        "",
        "## Recommendations",
        f"- **Job title:** {brief.recommendations.job_title}",
        f"- **Salary band:** {brief.recommendations.salary_band}",
        f"- **Lead the job description with:** {', '.join(brief.recommendations.top_skills) or 'n/a'}",
        "",
        "## Top skills (counted once per posting)",
        "| Skill | Postings | % of postings |",
        "|---|---|---|",
    ]
    for s in brief.top_skills[:10]:
        lines.append(f"| {s.skill} | {s.postings} | {s.pct_of_postings}% |")
    lines += ["", "## Top hiring employers", "| Employer | Postings |", "|---|---|"]
    for e in brief.top_employers:
        lines.append(f"| {e.employer} | {e.postings} |")

    notes = brief.run_notes
    plan = notes.search_plan
    lines += [
        "",
        "## Run notes",
        f"- **Questions asked:** {len(notes.questions_asked) or 'none (request was clear)'}",
    ]
    for qa in notes.questions_asked:
        lines.append(f"  - Q: {qa.question}  \n    A: {qa.answer}")
    lines += [
        f"- **Search plan:** titles {plan.get('title_variants')}, location '{plan.get('location') or 'whole country'}', "
        f"last {plan.get('max_days_old')} days, target {plan.get('target_postings')} postings",
        f"- **Plan review:** {notes.plan_review}",
        f"- **Fetch attempts:** {notes.fetch_attempts} (raw postings returned: {notes.postings_fetched_total}, "
        f"relevant after filter + dedupe: {notes.postings_analysed})",
    ]
    for step in notes.broadening_steps:
        lines.append(f"  - {step}")
    lines.append("- **Assumptions:**" + ("" if notes.assumptions else " none"))
    for a in notes.assumptions:
        lines.append(f"  - {a}")
    lines.append("- **Data warnings:**" + ("" if notes.warnings else " none"))
    for w in notes.warnings:
        lines.append(f"  - {w}")
    lines.append(f"- **Models:** {', '.join(f'{k}={v}' for k, v in notes.models_used.items())}")

    lines += ["", "## Evidence (sample of postings analysed — full list in brief.json)",
              "| Title | Company | Location | Posted | Annual salary |", "|---|---|---|---|---|"]
    for p in brief.evidence[:15]:
        title = f"[{p.title}]({p.url})" if p.url else p.title
        lines.append(f"| {title} | {p.company} | {p.location} | {p.created} | {fmt_money(p.annual_salary, cur)} |")
    return "\n".join(lines) + "\n"


def render_run_log(state):
    """A short log of what the agent did: questions, decisions, routing. Saved next to the brief."""
    lines = [f"# Run log", "", f"**Request:** `{state.get('raw_request', '')}`", "",
             "## Questions the agent asked"]
    history = state.get("clarification_history", [])
    if not history:
        lines.append("None. The request was clear, so the graph skipped the clarify pause.")
    for h in history:
        lines.append(f"- **Q:** {h['question']}\n  **A:** {h['answer']}")
    lines += ["", f"## Plan review", state.get("plan_review_note", ""), "", "## Step-by-step trace"]
    for i, step in enumerate(state.get("trace", []), 1):
        lines.append(f"{i}. {step}")
    return "\n".join(lines) + "\n"

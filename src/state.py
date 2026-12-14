# The typed graph state. Every node reads from it and returns only the fields it changes.

import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    # ---------- Step 1: intake ----------
    raw_request: str              # what the user typed, e.g. "Engineer, Texas"
    role: str                     # cleaned role, e.g. "Software Engineer"
    location: str                 # cleaned location, e.g. "Austin"
    country_code: str             # Adzuna country code, e.g. "us"
    seniority: str                # optional
    work_mode: str                # optional (remote / hybrid / on-site)
    currency: str                 # currency of the postings (local currency)
    preferred_currency: str       # currency the user asked for / saved in memory
    is_clear: bool                # result of the "request clear?" decision
    pending_questions: list[str]  # questions to ask in the clarify pause

    # ---------- Step 2: human-in-the-loop ----------
    clarification_history: list[dict]  # [{"question": ..., "answer": ...}]
    clarify_rounds: int                # how many times we already paused to ask
    review_plan_enabled: bool          # second pause on/off (approve or edit plan)
    plan_review_note: str              # what the user did with the plan

    # ---------- Step 3: plan + fetch ----------
    search_plan: dict             # SearchPlan as dict
    fetch_attempts: int           # how many fetches done (1 + retries)
    broadening_steps: list[str]   # what we changed when broadening
    postings: list[dict]          # clean, de-duplicated, relevant postings
    postings_fetched_total: int   # raw postings returned by the API (before filters)
    total_available: int          # total matching jobs Adzuna says exist
    fetch_errors: list[str]       # API errors / timeouts we handled

    # ---------- Step 4: analyse ----------
    # Parallel batch nodes (Send API) each add one item -> operator.add merges the lists
    batch_results: Annotated[list[dict], operator.add]
    stats: dict                   # all numbers, computed in Python

    # ---------- Step 5: brief ----------
    brief: dict                   # MarketBrief as dict (the JSON output)
    brief_markdown: str           # the Markdown output
    output_dir: str               # folder where the files were saved

    # ---------- Notes for the run ----------
    assumptions: list[str]                    # assumptions we made (shown in Run notes)
    trace: Annotated[list[str], operator.add]  # step-by-step log of the run (for UI / run log)

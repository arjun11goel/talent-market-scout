# Talent Market Scout: write-up

Arjun Goel · LangGraph, LangChain, Groq (Llama 3.3 70B / 3.1 8B), Gemini fallback, Adzuna, Pydantic, Streamlit

## Architecture

The agent is one LangGraph `StateGraph` with 11 nodes sharing a typed state:

intake → clarify (loops back to intake) → plan_search → review_plan → fetch_postings → broaden_search (loops back
to fetch) → prepare_batches → analyse_batch (parallel) → merge_results → write_brief → save_outputs

I split the work so the LLM handles language and Python handles numbers. The LLM:
- reads the request
- writes the clarifying questions
- suggests title variants
- decides the tool calls
- pulls skills out of each posting
- writes the summary and insights

Everything numeric is calculated in `analysis.py`:
- posting counts and recency
- top employers
- salary median and middle 50%
- the share of postings that disclose pay
- skill counts (once per posting, with spelling variants merged)

The confidence tags (High at 30+ postings, Medium at 10–29, Low below 10) and the salary band are also set
in code. I did this because the brief is meant to go to a client, and I wanted every figure to be traceable
to the postings listed in `brief.json`.

Both routing decisions are conditional edges in the graph rather than logic hidden in a prompt:
- `route_after_intake`: clear → plan, unclear → clarify
- `route_after_fetch`: 25+ relevant postings → analyse, otherwise broaden and fetch again (at most twice)

The batch step fans out with `Send`, and the parallel results merge through an `operator.add` reducer on
`batch_results`.

Adzuna is wrapped as a `@tool` and bound to the model. The model chooses which titles to search and how many
pages. Location, dates and country are taken from the approved plan, so the search can't drift.

For reliability:
- structured output goes through Pydantic, with a retry and then Gemini as a fallback
- if both fail, there's a keyword or template fallback, and it is recorded in the run notes
- the tool retries rate limits and timeouts and returns errors instead of raising them

## Human-in-the-loop

The first pause happens in `clarify`. It's triggered when intake finds:
- a vague role ("Engineer")
- a bare region ("Texas")
- or a country Adzuna doesn't support

The node calls `interrupt()` with the questions, and the `MemorySaver` checkpointer keeps the state for that
`thread_id`. The CLI or web app shows the questions, then calls `Command(resume=answers)` on the same thread.
LangGraph re-runs the clarify node, `interrupt()` returns the answers this time, and they're added to
`clarification_history`. The graph then goes back to intake to check again. If the answer is still vague it
asks once more. After two rounds it continues with its best guess and lists that under assumptions.

The second pause is optional. `review_plan` shows the search plan before any API calls. The user can approve
it or change the titles, location, date range or target, and the edited plan is validated again.

A LangGraph Store keeps user preferences (currency, last country) between runs for the same user id.

## Failure modes

- **Description snippets.** Adzuna only returns a snippet of each description, so skills listed later in an
  ad are missed and skill counts run low.
- **Hiring outlook.** Job postings measure demand, not candidate supply. The outlook is the LLM's judgement
  from volume, recency, number of employers and pay, not something I can measure.
- **Relevance filter.** It needs every core word of a title variant to appear in the posting title. That
  drops some valid ads with unusual titles. The second broadening step searches the whole country, so some
  postings then come from outside the city asked for.
- **Salary periods.** These are guessed from thresholds (for example, a USD figure under 15,000 is treated
  as monthly). Part-time or contract pay can be misread. Excluding Adzuna's estimated salaries is right, but
  it often leaves only a small sample.
- **Summary prose.** The tables and key numbers come from code. The summary sentences come from the LLM and
  are not checked word by word.
- **In-memory state.** A paused run and saved preferences are lost if the process restarts.
- **Free-tier speed.** Groq's tokens-per-minute limit makes runs over 200 postings slow, so I cap batch
  concurrency at 3.

## What's next

1. Move the checkpointer and store to Postgres so pauses and preferences survive restarts and work for many users.
2. Build a small eval set in LangSmith: requests with the expected clarify/skip decision, plus hand-checked
   stats for a few runs. Run it whenever a prompt or model changes.
3. Use full job descriptions where the terms allow, and merge skill synonyms with embeddings instead of a
   fixed list.
4. Add supply-side data, such as time-to-fill from past campaigns, so the hiring outlook isn't based only on demand.
5. Compare against previous months with Adzuna's history endpoint, and add currency conversion.
6. Export a client-ready PDF and a share link for CSMs.

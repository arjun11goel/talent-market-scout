# Talent Market Scout

An agent that takes a hiring request like "Data Analyst, Bangalore", pulls real job postings from Adzuna,
and writes a short market brief: how many jobs are open, what they pay, which skills employers ask for,
and how hard the role is likely to be to fill.

I built it for the Joveo AI Enablement assessment with LangGraph and LangChain. If the request is vague
("Engineer, Texas") it stops and asks me what I meant before searching, and it can also pause so I can
check the search plan before it spends API calls.

Live app: [_Streamlit link_](https://talent-market.streamlit.app/) · Write-up: [docs/WRITEUP.md](docs/WRITEUP.md) · Example outputs: [samples/](samples/)

![Brief in the web app](docs/images/brief.png)

## How it works

```mermaid
flowchart TD
    S([START]) --> intake[intake]
    intake -->|clear| plan[plan_search]
    intake -->|unclear| clarify[[clarify - interrupt]]
    clarify -->|answers| intake
    plan --> review[[review_plan - interrupt]]
    review --> fetch[fetch_postings - search_jobs tool]
    fetch -->|too few, retries left| broaden[broaden_search]
    broaden --> fetch
    fetch -->|enough / retries used| prep[prepare_batches]
    prep -->|Send, one per batch| batch[analyse_batch]
    batch --> merge[merge_results]
    merge --> brief[write_brief]
    brief --> save[save_outputs]
    save --> E([END])
```

1. **intake** reads the request into fields (role, location, country, seniority...) and decides if it is
   specific enough to search. "Engineer" or a bare "Texas" is not.
2. **clarify** calls `interrupt()` with 1–3 questions. The run is saved by the checkpointer and continues
   with `Command(resume=answers)` on the same thread. The answers go back through intake, so a vague answer
   can get one follow-up. After 2 rounds it goes ahead with its best guess and notes that in the brief.
3. **plan_search** picks title variants, location, date range and a target number of postings.
   **review_plan** is an optional second pause where I can approve or edit that plan.
4. **fetch_postings** gives the model the `search_jobs` tool (Adzuna). The model chooses which titles to
   search and how many pages, and the code keeps location/dates/country fixed to the approved plan. Results
   are filtered for relevance and de-duplicated.
5. If there are fewer than 25 postings, **broaden_search** widens the search (older postings and simpler
   titles first, then the whole country) and fetches again. It does this at most twice, then carries on with
   what it has and says so in the brief.
6. Postings are split into batches of 25 and sent to **analyse_batch** in parallel with the `Send` API.
   Each batch extracts skills per posting. `batch_results` uses an `operator.add` reducer so the parallel
   results merge cleanly.
7. **merge_results** works out all the numbers in plain Python. **write_brief** asks the LLM for the summary,
   insights, recommendations and hiring outlook as a Pydantic object, then the code fills in the figures and
   confidence tags. **save_outputs** writes `brief.json`, `brief.md` and `run_log.md`.

### Things I decided on purpose

- **The LLM never calculates anything.** Salary median and middle 50%, pay-disclosure share, skill counts,
  recency and top employers all come from `src/analysis.py`. The LLM only sees those numbers and is told
  to use them as they are. Every posting used is listed in `brief.json` under `evidence`.
- **Confidence tags come from code.** High means 30+ postings back the insight, Medium 10–29, Low under 10.
  The thresholds are in `src/config.py`.
- **Adzuna's estimated salaries are left out.** Adzuna fills in a predicted salary when the employer doesn't
  give one (`salary_is_predicted`). Counting those would make the pay data look much better than it is.
- **Salaries are put on one basis.** Hourly values are multiplied by 2080 and monthly by 12, so everything
  is annual in the local currency. Skills are counted once per posting, and spelling variants are merged
  (Postgres / PostgreSQL, PowerBI / Power BI).
- **Two Groq models.** GPT-OSS 120B handles intake, planning, tool calls and the brief. Skill extraction
  runs once per batch, so it uses the smaller GPT-OSS 20B, which is faster and cheaper on the free tier. Gemini is the fallback.
- **Nothing should crash the run.** The tool retries rate limits and timeouts and returns errors as data.
  LLM calls retry, then fall back to Gemini, then to keyword matching or a template brief. Whatever
  fallback was used is listed in the brief's run notes.

### State

`src/state.py` is a `TypedDict`. The main fields:

| Field | What it holds |
|---|---|
| `raw_request` | what the user typed |
| `role`, `location`, `country_code`, `seniority`, `work_mode` | the parsed request |
| `currency`, `preferred_currency` | currency of the postings, and the one the user asked for (saved to memory) |
| `is_clear`, `pending_questions` | input to the first routing decision |
| `clarification_history`, `clarify_rounds` | questions asked, answers given, number of pauses |
| `review_plan_enabled`, `plan_review_note` | second pause on/off and what the user did |
| `search_plan` | titles, location, date range, target |
| `fetch_attempts`, `broadening_steps` | input to the second routing decision |
| `postings`, `postings_fetched_total`, `total_available`, `fetch_errors` | cleaned postings and raw counts |
| `batch_results` | skills from each parallel batch (merged with `operator.add`) |
| `stats` | every number in the brief |
| `brief`, `brief_markdown`, `output_dir` | the outputs |
| `assumptions`, `trace` | run notes and a step-by-step log |

User preferences (currency, last country) are stored in a LangGraph `InMemoryStore`, so they carry
across runs for the same user id.

## Stack

Python 3.12, LangGraph, LangChain, Groq (GPT-OSS 120B + GPT-OSS 20B), Gemini 3.8 Flash as fallback, Adzuna API,
Pydantic, Streamlit, pytest, LangSmith for tracing. Everything runs on free tiers.

```
talent-market-scout/
├── main.py          command-line runner
├── app.py           Streamlit app
├── src/
│   ├── config.py    models, thresholds, limits
│   ├── state.py     graph state
│   ├── schemas.py   Pydantic models
│   ├── prompts.py   prompts
│   ├── llm.py       Groq / Gemini setup with retry and fallback
│   ├── tools.py     search_jobs tool (Adzuna)
│   ├── analysis.py  salary, skills, demand, confidence
│   ├── nodes.py     graph nodes and routing functions
│   ├── report.py    Markdown brief and run log
│   └── graph.py     builds and compiles the graph
├── samples/         two real runs
├── tests/           offline tests
└── docs/            write-up, graph, screenshots
```

## Running it

You need free keys from [Adzuna](https://developer.adzuna.com/), [Groq](https://console.groq.com/keys)
and, for the fallback, [Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/arjun11goel/talent-market-scout.git
cd talent-market-scout
pip install uv
uv venv --python 3.12
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
uv pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Fill in `.env`, then:

```bash
python main.py "Data Analyst, Bangalore"            # clear request, no questions
python main.py "Engineer, Texas" --review-plan      # asks questions, then shows the plan
streamlit run app.py                                # web app
python -m pytest -q                                 # 20 tests, no keys needed
```

Each run writes `brief.json`, `brief.md` and `run_log.md` to `outputs/`. `--save-sample <folder>` copies
them somewhere else, which is how I made the files in `samples/`. `--user <id>` sets whose preferences are
remembered. `python main.py --graph` writes the compiled graph to `docs/graph.mmd`.

To see a 200+ posting run, choose edit at the plan review and set the target to 300.

**Tracing.** If `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set, every node, LLM call and tool
call shows up in LangSmith under the project in `LANGSMITH_PROJECT`. No code changes are needed.

![LangSmith trace of one run](docs/images/langsmith.png)

**Tests.** They swap in a fake LLM and a fake Adzuna response, so they run offline. They cover both pauses,
the retry limit, batching above 200 postings, API timeouts, salary conversion, skill merging and memory
across runs.

**Deploying.** On share.streamlit.io, point it at `app.py`, pick Python 3.12, and paste the keys from `.env`
into Secrets in TOML form (`GROQ_API_KEY = "..."`).

## Edge cases

| Situation | What happens |
|---|---|
| More than 200 postings | Batches of 25, analysed in parallel and merged |
| Niche role or small town | Broadens up to twice, then continues with a "directional only" warning |
| Vague request or vague answer | Asks again once, then goes with a best guess listed under assumptions |
| Hourly / monthly / missing salary | Converted to annual, or left out; the band says when there isn't enough data |
| Adzuna rate limit, timeout or error | Retried with back-off; shown under data warnings if it still fails |
| Bad LLM output | Pydantic validation, retry, Gemini, then a keyword or template fallback |
| Country Adzuna doesn't cover | Treated as unclear, so the agent asks which country |

## Known limitations

- Adzuna only returns a snippet of each description, so skills mentioned further down a job ad are missed.
- Job ads show demand, not how many candidates are out there, so the hiring outlook is a judgement call
  based on volume, recency, employer count and pay.
- No currency conversion. Salaries stay in the local currency, and a different preferred currency is just noted.
- The checkpointer and store are in memory, so a paused run and saved preferences are lost on restart.
- On Groq's free tier, a 200+ posting run can take a few minutes because of the tokens-per-minute limit.

<h1 align="center">🔎 Talent Market Scout</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C?logo=langchain&logoColor=white" alt="LangGraph">
  <img src="https://img.shields.io/badge/LangChain-tools%20%26%20structured%20output-1C3C3C?logo=langchain&logoColor=white" alt="LangChain">
  <img src="https://img.shields.io/badge/Groq-GPT--OSS%20120B%20%2F%2020B-F55036" alt="Groq">
  <img src="https://img.shields.io/badge/Gemini-fallback-8E75B2?logo=googlegemini&logoColor=white" alt="Gemini">
  <img src="https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white" alt="Pydantic">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangSmith-tracing-1C3C3C?logo=langchain&logoColor=white" alt="LangSmith">
  <img src="https://img.shields.io/badge/Adzuna-jobs%20API-2E7D32" alt="Adzuna API">
  <img src="https://img.shields.io/badge/pytest-21%20passing-0A9EDC?logo=pytest&logoColor=white" alt="21 tests passing">
</p>

<p align="center"><b>A human-in-the-loop LangGraph agent that turns a hiring request into a talent market brief built from live job postings.</b></p>

I give it a request like "Data Analyst, Bangalore". It pulls real postings from the Adzuna API and tells me
how many jobs are open, what they pay, which skills employers keep asking for, and how hard the role is
likely to be to fill. If the request is vague, like "Engineer, Texas", it stops and asks me what I meant
before searching. It can also pause so I can check or edit the search plan before it spends API calls.

I built it for recruiters and customer success managers who need a quick, honest read on a role's market before advising a client, without spending an hour going through job boards. I made the language model handle the language work (understanding the request, planning the search, pulling skills out of postings, writing the summary). Every number is calculated in plain Python, so each figure in the brief can be traced back to the postings it came from. Each insight carries a confidence tag based on how many postings support it, and the brief ends with run notes showing what the agent asked, assumed and broadened along the way.

<p align="center">
  <a href="https://talent-market.streamlit.app/"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live app"></a>
  &nbsp;
  <a href="docs/WRITEUP.md"><img src="https://img.shields.io/badge/Write--up-1%20page-4B5563?logo=readthedocs&logoColor=white" alt="Write-up"></a>
  &nbsp;
  <a href="samples/"><img src="https://img.shields.io/badge/Samples-clear%20%2B%20ambiguous%20runs-4B5563?logo=json&logoColor=white" alt="Sample runs"></a>
</p>

<p align="center">
  <img src="docs/images/demo.gif" alt="Talent Market Scout: request, plan review and the finished brief" width="900">
</p>

<details>
<summary><b>More screenshots</b></summary>

| Request | Plan review (second pause) |
|---|---|
| ![Request](docs/images/request.png) | ![Plan review](docs/images/plan-review.png) |

| Key numbers and insights | Recommendations and top skills |
|---|---|
| ![Key numbers](docs/images/key-numbers-insights.png) | ![Recommendations](docs/images/recommendations-skills.png) |

| Evidence: the postings behind the numbers |
|---|
| ![Evidence](docs/images/evidence.png) |

</details>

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
   search and how many pages. The code keeps location, dates and country fixed to the approved plan, and
   makes sure every approved title gets searched. Results are filtered for relevance and de-duplicated.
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
  runs once per batch, so it uses the smaller GPT-OSS 20B, which is faster and cheaper on the free tier.
  If it fails, the batch is retried on the 120B, then on Gemini.
- **Nothing should crash the run.** The tool retries rate limits and timeouts and returns errors as data.
  LLM calls retry, then fall back to another model, then to keyword matching or a template brief. Whatever
  fallback was used is listed in the brief's run notes, and the app shows a warning.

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
python main.py --check                              # checks that every model name works
python main.py "Data Analyst, Bangalore"            # clear request, no questions
python main.py "Engineer, Texas" --review-plan      # asks questions, then shows the plan
streamlit run app.py                                # web app
python -m pytest -q                                 # 21 tests, no keys needed
```

Each run writes `brief.json`, `brief.md` and `run_log.md` to `outputs/`. `--save-sample <folder>` copies
them somewhere else, which is how I made the files in `samples/`. `--user <id>` sets whose preferences are
remembered. `python main.py --graph` writes the compiled graph to `docs/graph.mmd`.

To see a 200+ posting run, choose edit at the plan review and set the target to 300.

**Tracing.** With `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set, every node, LLM call and tool call
shows up in LangSmith. This chart shows my test runs, broken down by node:

![LangSmith run counts by node](docs/images/langsmith.png)

**Deployment.** The live app runs on Streamlit Community Cloud with Python 3.12. The keys from `.env` go into
the app's Secrets in TOML form (`GROQ_API_KEY = "..."`).

## Edge cases

| Situation | What happens |
|---|---|
| More than 200 postings | Batches of 25, analysed in parallel and merged |
| Niche role or small town | Broadens up to twice, then continues with a "directional only" warning |
| Vague request or vague answer | Asks again once, then goes with a best guess listed under assumptions |
| Hourly / monthly / missing salary | Converted to annual, or left out; the band says when there isn't enough data |
| Adzuna rate limit, timeout or error | Retried with back-off; shown under data warnings if it still fails |
| Bad LLM output | Pydantic validation, retry, another model, then a keyword or template fallback |
| Country Adzuna doesn't cover | Treated as unclear, so the agent asks which country |

## Known limitations

- Adzuna only returns a snippet of each description, so skills mentioned further down a job ad are missed.
- Job ads show demand, not how many candidates are out there, so the hiring outlook is a judgement call
  based on volume, recency, employer count and pay.
- No currency conversion. Salaries stay in the local currency, and a different preferred currency is just noted.
- The checkpointer and store are in memory, so a paused run and saved preferences are lost on restart.
- On Groq's free tier, a 200+ posting run can take a few minutes because of the tokens-per-minute limit.

# Sample runs

Two real runs of the agent (real Adzuna postings, real LLM calls). Each folder has:

- `brief.json`: the structured brief (Pydantic `MarketBrief`)
- `brief.md`: the same brief as readable Markdown
- `run_log.md`: the questions the agent asked (with answers) and the step-by-step trace

| Folder | Request | What it shows |
|---|---|---|
| `01_clear_data_analyst_bangalore/` | `Data Analyst, Bangalore` | Clear request: goes straight through, no questions |
| `02_ambiguous_engineer_texas/` | `Engineer, Texas` | Ambiguous request: the clarifying pause (`interrupt`) asks questions, resumes with the answers, then the plan-review pause |

Commands used to create them:

```bash
python main.py "Data Analyst, Bangalore" --save-sample samples/01_clear_data_analyst_bangalore
python main.py "Engineer, Texas" --review-plan --save-sample samples/02_ambiguous_engineer_texas
```

# Run log

**Request:** `Data Analyst, Bangalore`

## Questions the agent asked
None. The request was clear, so the graph skipped the clarify pause.

## Plan review
not reviewed (plan review turned off)

## Step-by-step trace
1. intake: role='Data Analyst', location='Bangalore', country='us' | clear -> plan the search
2. plan_search (default plan (LLM failed: NotFoundError)): titles=['Data Analyst'], location='Bangalore', last 30 days, target 100 postings
3. review_plan: skipped (turned off)
4. fetch_postings attempt 1: 1 tool call(s) ['Data Analyst x1p']; 0 raw, 0 relevant -> 0 unique total (model made no tool call; used the plan directly)
5. broaden_search: only 0 postings -> Broaden 1: date range -> last 60 days, titles without seniority words
6. fetch_postings attempt 2: 1 tool call(s) ['Data Analyst x1p']; 0 raw, 0 relevant -> 0 unique total (model made no tool call; used the plan directly)
7. broaden_search: only 0 postings -> Broaden 2: location 'Bangalore' -> whole country, last 90 days, search full text
8. fetch_postings attempt 3: 1 tool call(s) ['Data Analyst x1p']; 50 raw, 50 relevant -> 50 unique total (model made no tool call; used the plan directly)
9. prepare_batches: 50 postings -> 2 batch(es) of up to 25, analysed in parallel
10. analyse_batch 1: 25 postings via keyword_fallback, 25 filled by keyword fallback
11. analyse_batch 2: 25 postings via keyword_fallback, 25 filled by keyword fallback
12. merge_results: 50 postings, 2 with pay, 2 top skills, 7 warning(s)
13. write_brief: template brief (LLM failed), outlook = Favourable

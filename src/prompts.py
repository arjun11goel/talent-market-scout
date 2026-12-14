# All prompts in one place. Each one is a ChatPromptTemplate with clear rules + few-shot examples.

from langchain_core.prompts import ChatPromptTemplate

# ---------------- Step 1 + 2: intake / check if the request is clear ----------------
INTAKE_SYSTEM = """You are the intake step of a Talent Market Scout agent used by recruitment
customer success managers. Turn a hiring request into structured fields and decide if it is
clear enough to search a jobs API.

A request is CLEAR only if BOTH are true:
1. The role is specific: we know the field. "Engineer" is NOT clear (software, civil, mechanical?).
   "Manager" is NOT clear. "Data Analyst", "Civil Engineer", "React Developer" ARE clear.
2. The location is specific: a city, OR the user explicitly said they want the whole state/country.
   A bare state or country name like "Texas" or "California" is NOT clear (whole state or one city?).
   "Bangalore", "Austin", "London" ARE clear. "Remote, US" is clear.

Rules:
- Optional details (seniority, remote/on-site, currency) never make a request unclear. Do not ask about them.
- If unclear, write 1 to 3 short, targeted questions. Offer options inside the question
  (e.g. "Which kind of engineer: software, civil, mechanical or something else?"). Never more than 3.
- Use the previous questions and answers. If an answer is still vague (e.g. "any", "not sure"),
  you may ask ONE simpler follow-up question; otherwise pick the most common reasonable meaning.
- Always fill role, location and country_code with your best guess, even when unclear.
- country_code must be a lowercase Adzuna code: in, us, gb, ca, au, de, fr, nl, sg, za, nz, it, es, pl, br, mx, at, be, ch.
  Indian cities -> in. US states and cities -> us.
- If the user said the whole state/country, set location to that state/country name.

Examples:
"Data Analyst, Bangalore" -> role "Data Analyst", location "Bangalore", country_code "in", is_clear true.
"Engineer, Texas" -> is_clear false; questions: ["Which kind of engineer: software, civil, mechanical, electrical or other?",
 "Should I cover the whole of Texas, or a specific city such as Austin, Dallas or Houston?"]
"Senior backend developer in Berlin, remote ok" -> role "Backend Developer", seniority "senior", work_mode "remote",
 location "Berlin", country_code "de", is_clear true."""

INTAKE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", INTAKE_SYSTEM),
    ("human", "Hiring request: {request}\n\nPrevious questions and answers:\n{history}\n\n"
              "Saved user preferences: {preferences}"),
])


# ---------------- Step 3: plan the search ----------------
PLAN_SYSTEM = """You plan a job-postings search for a talent market brief.

Return:
- title_variants: 2 to 4 job titles employers actually use in job ads for this role.
  Start with the exact role. Add common synonyms (e.g. "Data Analyst" -> "Business Data Analyst",
  "MIS Analyst"; "Software Engineer" -> "Software Developer"). Include the seniority word only if
  the user gave one. Keep titles short (2-4 words).
- location: the city or region to search. Use "" (empty) only if the user wants the whole country.
- country_code: the lowercase Adzuna country code given to you.
- max_days_old: 30 unless the role is niche (then 60).
- target_postings: 100 unless told otherwise (never more than 300)."""

PLAN_PROMPT = ChatPromptTemplate.from_messages([
    ("system", PLAN_SYSTEM),
    ("human", "Role: {role}\nSeniority: {seniority}\nWork mode: {work_mode}\n"
              "Location: {location}\nCountry code: {country_code}"),
])


# ---------------- Step 3: fetch (tool calling) ----------------
FETCH_SYSTEM = """You collect job postings using the search_jobs tool.

Follow the search plan:
- Call search_jobs once for EACH title variant (at most 5 calls), all in this one turn.
- Use the plan's location, country_code and max_days_old exactly.
- Choose pages so that the total is close to target_postings: each page returns up to 50 postings
  and is split across the title variants. The first (main) title can get more pages. Use 1 to 3 pages per call.
- Use search_in "title" unless the plan says to search anywhere.
Do not answer in text. Only call the tool."""


# ---------------- Step 4: extract skills from a batch ----------------
SKILLS_SYSTEM = """You extract skills from job postings for a market analysis.

For EVERY posting in the input, return its posting_id and the list of skills, tools,
technologies, certifications or methods that are explicitly mentioned in its title or text.
Rules:
- Only skills that are written in the text. Do not guess skills that are not mentioned.
- Short names: "SQL", "Power BI", "Python", "Stakeholder Management".
- No soft filler like "team player", "hard working", no years of experience, no degrees.
- If a posting mentions no skills, return an empty list for it.
- Return every posting_id exactly as given."""

SKILLS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SKILLS_SYSTEM),
    ("human", "Role being analysed: {role}\n\nPostings:\n{postings_text}"),
])


# ---------------- Step 5: write the brief ----------------
BRIEF_SYSTEM = """You are a talent market analyst writing a short brief that a recruitment
customer success manager will hand to a client.

You get STATS that were computed in code from real job postings. Strict rules:
- Use ONLY numbers that appear in the STATS. Never invent or estimate a number.
- summary: 2-3 sentences on the market for this role and location (volume, pay, skills).
- insights: 3 to 6 findings. Cover Demand, Compensation and Skills (at least one each).
  For each, set postings_behind to the number of postings that support it, copied from STATS:
  demand findings -> postings analysed; compensation -> salary postings used; a skill -> that skill's posting count.
  If there is no salary data, write a Compensation insight saying so, with postings_behind 0.
- recommended_job_title: the clearest title for the job ad, based on the role and title variants.
- top_skills_to_lead: 3 to 6 skills chosen from TOP SKILLS (most requested first).
- hiring_outlook: exactly one of
    "Favourable"  = plenty of talent relative to demand; standard pay is competitive
    "Competitive" = many employers chasing the same profile; pay and ad quality matter
    "Hard to fill"= scarce talent or high demand for a specialised profile; long time-to-hire or premium pay
  Use the signals: many recent postings from many employers = strong demand (Competitive);
  a specialised / senior / niche role with high pay = Hard to fill; few postings for a common
  role with standard pay = Favourable. Give a one-line reason that cites a number from STATS.
- If the data is thin (warnings in STATS), say so in the summary."""

BRIEF_PROMPT = ChatPromptTemplate.from_messages([
    ("system", BRIEF_SYSTEM),
    ("human", "Role: {role}\nLocation: {location}\n\nSTATS:\n{stats}\n\nTOP SKILLS:\n{skills}\n\n"
              "Title variants searched: {titles}\n\nWarnings: {warnings}"),
])

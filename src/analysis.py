# Pure Python analysis: no LLM here.
# All numbers in the brief come from these functions, so every number traces back to real postings.

import re
import statistics
from collections import Counter
from datetime import datetime, timezone

from src.config import HIGH_CONFIDENCE_MIN, MEDIUM_CONFIDENCE_MIN

# ---------------- Skills: merge spelling variants ----------------
# key = lowercase variant, value = the name we show
SKILL_SYNONYMS = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL", "psql": "PostgreSQL",
    "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "t-sql": "SQL Server", "sql": "SQL", "nosql": "NoSQL", "mongodb": "MongoDB", "mongo": "MongoDB",
    "python": "Python", "python3": "Python", "r": "R", "java": "Java",
    "javascript": "JavaScript", "js": "JavaScript", "typescript": "TypeScript", "ts": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "c#": "C#", "c sharp": "C#", ".net": ".NET", "dotnet": ".NET", "c++": "C++", "cpp": "C++", "go": "Go", "golang": "Go",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "ms power bi": "Power BI",
    "tableau": "Tableau", "looker": "Looker", "qlik": "Qlik", "qlikview": "Qlik", "qlik sense": "Qlik",
    "aws": "AWS", "amazon web services": "AWS", "azure": "Azure", "microsoft azure": "Azure",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "docker": "Docker", "kubernetes": "Kubernetes", "k8s": "Kubernetes",
    "machine learning": "Machine Learning", "ml": "Machine Learning",
    "deep learning": "Deep Learning", "nlp": "NLP", "natural language processing": "NLP",
    "statistics": "Statistics", "statistical analysis": "Statistics",
    "data visualization": "Data Visualization", "data visualisation": "Data Visualization",
    "pandas": "Pandas", "numpy": "NumPy", "spark": "Spark", "apache spark": "Spark", "pyspark": "Spark",
    "hadoop": "Hadoop", "snowflake": "Snowflake", "airflow": "Airflow", "apache airflow": "Airflow",
    "etl": "ETL", "git": "Git", "github": "Git", "ci/cd": "CI/CD", "cicd": "CI/CD",
    "rest": "REST APIs", "rest api": "REST APIs", "rest apis": "REST APIs", "restful apis": "REST APIs",
    "autocad": "AutoCAD", "auto cad": "AutoCAD", "solidworks": "SolidWorks", "solid works": "SolidWorks",
    "communication": "Communication", "communication skills": "Communication",
    "stakeholder management": "Stakeholder Management", "sap": "SAP",
    "llm": "LLMs", "llms": "LLMs", "large language models": "LLMs", "genai": "Generative AI",
    "generative ai": "Generative AI", "langchain": "LangChain", "fastapi": "FastAPI", "django": "Django",
    "flask": "Flask", "linux": "Linux", "agile": "Agile", "scrum": "Agile", "jira": "Jira",
}


def normalize_skill(skill):
    """'  Postgres ' -> 'PostgreSQL',  'power-bi' -> 'Power BI'."""
    text = (skill or "").strip().lower()
    text = re.sub(r"[\s\-_]+", " ", text).strip(" .,;:()")
    if not text or len(text) > 40:
        return None
    if text in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[text]
    if text.replace(" ", "") in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[text.replace(" ", "")]
    # unknown skill: keep it, in Title Case (but keep short acronyms upper case)
    return text.upper() if len(text) <= 3 else text.title()


def keyword_skills(text):
    """Fallback when the LLM fails: find known skills in the text with simple word matching."""
    text = " " + (text or "").lower() + " "
    found = set()
    for variant, name in SKILL_SYNONYMS.items():
        if len(variant) <= 2:          # skip tiny words like "r", "go", "ml" (too many false hits)
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(variant) + r"(?![a-z0-9])", text):
            found.add(name)
    return sorted(found)


def count_skills(skills_by_posting, total_postings, top_n=15):
    """skills_by_posting = {posting_id: [skills]}. Each skill counted ONCE per posting."""
    counter = Counter()
    for skills in skills_by_posting.values():
        unique = {normalize_skill(s) for s in skills}
        unique.discard(None)
        counter.update(unique)
    result = []
    for skill, n in counter.most_common(top_n):
        pct = round(100 * n / total_postings, 1) if total_postings else 0.0
        result.append({"skill": skill, "postings": n, "pct_of_postings": pct})
    return result


# ---------------- Salary: one currency, one period (per year) ----------------
def to_annual(value, currency):
    """Detect hourly / monthly numbers and convert to annual. Returns (annual_value, period_detected)."""
    if value is None or value <= 0:
        return None, None
    if value < 300:
        return value * 2080, "hourly"          # 40 hours x 52 weeks
    monthly_limit = 100000 if currency == "INR" else 15000
    if value < monthly_limit:
        return value * 12, "monthly"
    return value, "annual"


def posting_salary(posting, currency):
    """Annual salary for one posting, or None. Adzuna-estimated salaries are NOT counted."""
    if posting.get("salary_is_predicted"):
        return None, None
    low, high = posting.get("salary_min"), posting.get("salary_max")
    if low and high:
        value = (float(low) + float(high)) / 2
    else:
        value = float(low or high or 0)
    return to_annual(value, currency)


def salary_stats(postings, currency):
    values = []
    converted = Counter()
    predicted = 0
    for p in postings:
        if p.get("salary_is_predicted"):
            predicted += 1
            continue
        annual, period = posting_salary(p, currency)
        if annual:
            values.append(annual)
            if period != "annual":
                converted[period] += 1

    total = len(postings)
    result = {
        "currency": currency,
        "period": "per year",
        "n": len(values),
        "median": None, "p25": None, "p75": None,
        "disclosure_pct": round(100 * len(values) / total, 1) if total else 0.0,
        "predicted_count": predicted,
        "converted_counts": dict(converted),
    }
    if len(values) == 1:
        result["median"] = result["p25"] = result["p75"] = int(values[0])
    elif len(values) >= 2:
        q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
        result["median"], result["p25"], result["p75"] = int(q2), int(q1), int(q3)
    return result


# ---------------- Demand & volume ----------------
def age_in_days(created, now):
    try:
        date = datetime.fromisoformat(created.replace("Z", "+00:00"))
        return max(0, (now - date).days)
    except (ValueError, AttributeError):
        return None


def demand_stats(postings, total_available, now=None):
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (age_in_days(p.get("created", ""), now) for p in postings) if a is not None]
    employers = Counter(p["company"] for p in postings if p.get("company") and p["company"] != "Unknown")
    return {
        "postings_analysed": len(postings),
        "total_available": total_available,
        "unique_employers": len(employers),
        "last_7_days": sum(1 for a in ages if a <= 7),
        "last_30_days": sum(1 for a in ages if a <= 30),
        "median_age_days": statistics.median(ages) if ages else None,
        "top_employers": [{"employer": e, "postings": n} for e, n in employers.most_common(8)],
    }


# ---------------- Confidence tags ----------------
def confidence_for(n_postings):
    """High: 30+ postings, Medium: 10-29, Low: under 10."""
    if n_postings >= HIGH_CONFIDENCE_MIN:
        return "High"
    if n_postings >= MEDIUM_CONFIDENCE_MIN:
        return "Medium"
    return "Low"


# ---------------- Relevance + dedupe (used by the fetch step) ----------------
SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "head", "associate",
                   "entry", "level", "mid", "i", "ii", "iii", "intern", "trainee", "graduate", "the", "of", "and"}


def title_words(title):
    words = re.findall(r"[a-z0-9#+.]+", (title or "").lower())
    return [w for w in words if w not in SENIORITY_WORDS]


def is_relevant(posting_title, title_variants):
    """Relevant if ALL core words of at least one title variant appear in the posting title."""
    words = set(title_words(posting_title))
    for variant in title_variants:
        core = title_words(variant)
        if core and all(w in words for w in core):
            return True
    return False


def dedupe(postings):
    """Remove duplicates by Adzuna id, and by (title, company, location) for re-posted ads."""
    seen_ids, seen_keys, unique = set(), set(), []
    for p in postings:
        key = (p["title"].lower(), p["company"].lower(), p["location"].lower())
        if p["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        unique.append(p)
    return unique

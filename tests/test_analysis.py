# Unit tests for the pure-Python analysis (the numbers in the brief).

from src.analysis import (confidence_for, count_skills, dedupe, is_relevant, keyword_skills,
                          normalize_skill, salary_stats, to_annual)


def test_skill_variants_merge():
    assert normalize_skill("Postgres") == normalize_skill("PostgreSQL") == "PostgreSQL"
    assert normalize_skill("power-bi") == "Power BI"
    assert normalize_skill("  K8s ") == "Kubernetes"


def test_skill_counted_once_per_posting():
    result = count_skills({"p1": ["SQL", "sql", "SQL "], "p2": ["Postgres", "PostgreSQL"]}, total_postings=2)
    counts = {r["skill"]: r["postings"] for r in result}
    assert counts == {"SQL": 1, "PostgreSQL": 1}


def test_salary_period_conversion():
    assert to_annual(40, "USD") == (40 * 2080, "hourly")
    assert to_annual(5000, "USD") == (60000, "monthly")
    assert to_annual(50000, "INR") == (600000, "monthly")
    assert to_annual(900000, "INR") == (900000, "annual")
    assert to_annual(None, "USD") == (None, None)


def test_salary_stats_excludes_predicted_and_missing():
    postings = [
        {"salary_min": 100000, "salary_max": 100000, "salary_is_predicted": False},
        {"salary_min": 200000, "salary_max": 200000, "salary_is_predicted": False},
        {"salary_min": 300000, "salary_max": 300000, "salary_is_predicted": True},   # estimated -> excluded
        {"salary_min": None, "salary_max": None, "salary_is_predicted": False},       # no pay -> excluded
    ]
    s = salary_stats(postings, "USD")
    assert s["n"] == 2
    assert s["median"] == 150000
    assert s["disclosure_pct"] == 50.0
    assert s["predicted_count"] == 1


def test_no_salary_data():
    s = salary_stats([{"salary_min": None, "salary_max": None}], "USD")
    assert s["n"] == 0 and s["median"] is None


def test_confidence_thresholds():
    assert confidence_for(30) == "High"
    assert confidence_for(29) == "Medium"
    assert confidence_for(10) == "Medium"
    assert confidence_for(9) == "Low"


def test_relevance_and_dedupe():
    assert is_relevant("Senior Data Analyst II", ["Data Analyst"])
    assert not is_relevant("Data Engineer", ["Data Analyst"])
    postings = [
        {"id": "1", "title": "Data Analyst", "company": "A", "location": "X"},
        {"id": "1", "title": "Data Analyst", "company": "A", "location": "X"},   # same id
        {"id": "2", "title": "data analyst", "company": "a", "location": "x"},   # re-posted ad
        {"id": "3", "title": "Data Analyst", "company": "B", "location": "X"},
    ]
    assert [p["id"] for p in dedupe(postings)] == ["1", "3"]


def test_keyword_fallback():
    assert keyword_skills("Need SQL, Power BI and Postgres") == ["PostgreSQL", "Power BI", "SQL"]

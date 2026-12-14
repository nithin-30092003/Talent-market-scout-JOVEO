"""Deterministic cleaning, salary and skills logic."""
from agent.nodes import _numbers_ok
from services import market_analyzer as ma
from services.data_cleaner import dedupe, filter_relevant
from services.salary_normalizer import normalise_salary, percentile


def P(**kw):
    base = {"id": None, "title": "Data Analyst", "employer": "Acme", "location": "Bangalore",
            "salary_currency": "GBP", "salary_is_predicted": False}
    return {**base, **kw}


def test_dedupe_by_id_then_by_content():
    ps = [P(id="1"), P(id="1"), P(id="2"), P(id="3", employer="Other")]
    unique, removed = dedupe(ps)
    assert [p["id"] for p in unique] == ["1", "3"]       # id 2 = same title/employer/location as id 1
    assert removed == 2


def test_employer_legal_suffixes_merged():
    from services.data_cleaner import canonical_employer
    assert canonical_employer("Oracle Corporation") == canonical_employer("Oracle") == "Oracle"
    assert canonical_employer("Acme Pvt. Ltd.") == "Acme"
    assert canonical_employer("BSR & Co. LLP") == "BSR & Co"             # 'Co' mid-name is kept
    assert canonical_employer("Coca-Cola Company") == "Coca-Cola Company"
    d = ma.demand_stats([P(id="1", employer="Oracle"), P(id="2", employer="Oracle Corporation")])
    assert d["distinct_employers"] == 1


def test_relevance_filter_drops_unrelated_titles():
    ps = [P(title="Senior Data Analyst"), P(title="Data Engineer"), P(title="Business Analyst")]
    kept, dropped = filter_relevant(ps, ["Data Analyst"])
    assert [p["title"] for p in kept] == ["Senior Data Analyst"] and dropped == 2


def test_salary_periods_annualised_and_missing_excluded():
    assert normalise_salary(P(salary_min=15, salary_max=17))["annual"] == 16 * 2080       # hourly
    assert normalise_salary(P(salary_min=3000, salary_max=3000))["period"] == "monthly"
    assert normalise_salary(P(salary_min=40000, salary_max=50000))["annual"] == 45000
    assert normalise_salary(P(salary_min=None, salary_max=None)) is None                  # never zero
    assert normalise_salary(P(salary_min=40000, salary_max=50000, salary_is_predicted=True)) is None
    assert normalise_salary(P(salary_min=50000, salary_max=50000, salary_currency="INR"))["period"] == "monthly"


def test_compensation_stats_percentiles_and_disclosure():
    ps = [P(id=str(i), salary_min=v, salary_max=v) for i, v in enumerate([30000, 40000, 50000, 60000])]
    ps += [P(id="x", salary_min=None, salary_max=None)]
    c = ma.compensation_stats(ps)
    assert c["postings_with_disclosed_pay"] == 4 and c["disclosure_rate_pct"] == 80.0
    assert c["median"] == 45000 and c["p25"] == 37500 and c["p75"] == 52500
    assert percentile([1.0], 0.5) == 1.0


def test_skill_variants_merged_and_counted_once_per_posting():
    ps = [P(id="1"), P(id="2")]
    skills = {"1": ["Postgres", "PostgreSQL", "postgresql", "SQL"], "2": ["Amazon Web Services", "AWS", "Java Script"]}
    top = {s["skill"]: s["postings"] for s in ma.skills_stats(ps, skills)["top_skills"]}
    assert top["PostgreSQL"] == 1 and top["AWS"] == 1 and top["JavaScript"] == 1


def test_keyword_fallback_extractor():
    assert {"SQL", "Power BI", "Python"} <= set(ma.keyword_skills("Need SQL, PowerBI and Python3"))
    assert "R" not in ma.keyword_skills("Strong communication")          # risky one-letter alias skipped


def test_confidence_thresholds():
    assert [ma.confidence_for(n) for n in (30, 29, 10, 9)] == ["High", "Medium", "Medium", "Low"]


def test_number_guard():
    assert _numbers_ok("SQL appears in 31 postings", "SQL is requested in 31 of 50 postings (62.0%).")
    assert not _numbers_ok("SQL appears in 75% of postings", "SQL is requested in 31 of 50 postings (62.0%).")

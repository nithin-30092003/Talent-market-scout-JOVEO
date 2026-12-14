"""Deterministic market statistics. The LLM extracts skills per posting; this module
does all the counting, percentiles and confidence tagging, so every number in the
brief can be traced to specific postings.
"""
import re
from collections import Counter
from datetime import datetime, timezone

from services.data_cleaner import canonical_employer
from services.salary_normalizer import ASSUMPTION, normalise_salary, percentile

# ------------------------------------------------------------------ confidence
HIGH_MIN, MEDIUM_MIN = 30, 10
CONFIDENCE_RULE = (f"High: >= {HIGH_MIN} supporting postings; Medium: {MEDIUM_MIN}-{HIGH_MIN - 1}; "
                   f"Low: < {MEDIUM_MIN} (directional only). 30 is the usual minimum for a stable "
                   "median/quartile estimate; below 10 a single employer can swing the result. "
                   "An insight citing several facts takes the lowest of their confidences.")


def confidence_for(n: int) -> str:
    return "High" if n >= HIGH_MIN else "Medium" if n >= MEDIUM_MIN else "Low"


# ------------------------------------------------------------------ skills
# Canonical name -> spelling variants (lower-case). Matching is case-insensitive.
SKILL_ALIASES = {
    "SQL": ["sql"], "PostgreSQL": ["postgres", "postgresql", "postgre sql"], "MySQL": ["mysql"],
    "Python": ["python", "python3"], "R": ["r", "r programming"], "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "power-bi", "pbi"], "Tableau": ["tableau"], "Looker": ["looker"],
    "JavaScript": ["javascript", "java script", "js"], "TypeScript": ["typescript", "ts"], "Java": ["java"],
    "C#": ["c#", "csharp", "c sharp"], "C++": ["c++", "cpp"], "Go": ["go", "golang"],
    "Machine Learning": ["machine learning", "ml"], "Deep Learning": ["deep learning", "dl"],
    "AWS": ["aws", "amazon web services"], "Azure": ["azure", "microsoft azure"], "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Spark": ["spark", "apache spark", "pyspark"], "Kubernetes": ["kubernetes", "k8s"], "Docker": ["docker"],
    "React": ["react", "reactjs", "react.js"], "Node.js": ["node", "nodejs", "node.js"],
    "Statistics": ["statistics", "statistical analysis"], "Data Visualization": ["data visualization", "data visualisation", "visualization", "visualisation"],
    "ETL": ["etl", "elt"], "Snowflake": ["snowflake"], "Git": ["git", "github"], "Linux": ["linux"],
    "AutoCAD": ["autocad", "auto cad"], "SolidWorks": ["solidworks", "solid works"], "MATLAB": ["matlab"],
    "Communication": ["communication", "communication skills", "verbal communication", "written communication"],
    "Stakeholder Management": ["stakeholder management", "stakeholder engagement"],
    "Problem Solving": ["problem solving", "problem-solving"], "Agile": ["agile", "scrum"],
}
_ALIAS_TO_CANON = {alias: canon for canon, aliases in SKILL_ALIASES.items() for alias in aliases}
for _canon in SKILL_ALIASES:
    _ALIAS_TO_CANON[_canon.lower()] = _canon

# Short aliases that are also ordinary words / letters are risky for keyword fallback.
_UNSAFE_FOR_REGEX = {"r", "go", "js", "ts", "ml", "dl", "pbi", "node", "git"}


def canonical_skill(name: str) -> str:
    """Map spelling variants onto one name ('Postgres' -> 'PostgreSQL'); unknown skills pass through."""
    key = re.sub(r"\s+", " ", name.strip().lower())
    return _ALIAS_TO_CANON.get(key, re.sub(r"\s+", " ", name.strip()))


def keyword_skills(text: str) -> list[str]:
    """Fallback extractor used if the LLM batch fails: dictionary match only."""
    text = (text or "").lower()
    found = set()
    for alias, canon in _ALIAS_TO_CANON.items():
        if alias in _UNSAFE_FOR_REGEX:
            continue
        if re.search(rf"(?<![a-z0-9+#]){re.escape(alias)}(?![a-z0-9+#])", text):
            found.add(canon)
    return sorted(found)


# ------------------------------------------------------------------ stats
def _parse_date(s: str | None):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def demand_stats(postings: list[dict], now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    ages = [(now - d).days for d in (_parse_date(p.get("created")) for p in postings) if d]
    employers = Counter(canonical_employer(p["employer"]) for p in postings if p.get("employer"))
    titles = Counter(p["title"] for p in postings if p.get("title"))
    n = len(postings)
    top5 = employers.most_common(5)
    return {
        "relevant_postings": n,
        "with_posting_date": len(ages),
        "posted_last_7_days": sum(a <= 7 for a in ages),
        "posted_last_30_days": sum(a <= 30 for a in ages),
        "median_age_days": sorted(ages)[len(ages) // 2] if ages else None,
        "distinct_employers": len(employers),
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(10)],
        "top5_employer_share_pct": round(100 * sum(c for _, c in top5) / n, 1) if n else 0.0,
        "top_titles": [{"title": t, "postings": c} for t, c in titles.most_common(5)],
    }


def compensation_stats(postings: list[dict]) -> dict:
    norm = [(p, s) for p in postings if (s := normalise_salary(p))]
    vals = sorted(s["annual"] for _, s in norm)
    n, k = len(postings), len(vals)
    currency = next((s["currency"] for _, s in norm), None) or next(
        (p.get("salary_currency") for p in postings if p.get("salary_currency")), None)
    predicted = sum(1 for p in postings if p.get("salary_is_predicted"))
    out = {
        "currency": currency, "period": "annual",
        "postings_with_disclosed_pay": k,
        "disclosure_rate_pct": round(100 * k / n, 1) if n else 0.0,
        "predicted_salaries_excluded": predicted,
        "periods_detected": dict(Counter(s["period"] for _, s in norm)),
        "assumption": ASSUMPTION,
    }
    if k:
        out.update({
            "min": round(vals[0]), "p25": round(percentile(vals, 0.25)), "median": round(percentile(vals, 0.5)),
            "p75": round(percentile(vals, 0.75)), "max": round(vals[-1]),
            "example_posting_ids": [p.get("id") for p, _ in norm[:5]],
        })
    return out


def skills_stats(postings: list[dict], skills_by_posting: dict[str, list[str]], top_n: int = 15) -> dict:
    """Count each canonical skill once per posting."""
    counts, display = Counter(), {}
    for p in postings:
        raw = skills_by_posting.get(p.get("id") or "", [])
        keys = set()
        for s in raw:
            if s and s.strip():
                canon = canonical_skill(s)
                keys.add(canon.lower())               # case-insensitive: 'sql server' == 'SQL Server'
                display.setdefault(canon.lower(), canon)
        counts.update(keys)                           # a set, so once per posting
    n = len(postings)
    covered = sum(1 for p in postings if skills_by_posting.get(p.get("id") or ""))
    return {
        "postings_with_skills": covered,
        "top_skills": [{"skill": display[k], "postings": c, "share_pct": round(100 * c / n, 1)}
                       for k, c in counts.most_common(top_n)] if n else [],
    }


def fmt_money(v: float | None, cur: str | None) -> str:
    return "n/a" if v is None else f"{cur or ''} {v:,.0f}".strip()


def build_facts(demand: dict, comp: dict, skills: dict, total_available: int, days: int,
                broadened_geo: str | None) -> list[dict]:
    """Numbered facts the LLM must cite. Each carries its own sample size + confidence."""
    n = demand["relevant_postings"]
    facts = [{
        "id": "F1", "n": n,
        "text": f"{n} unique relevant postings analysed from the last {days} days "
                f"(Adzuna reported {total_available} keyword matches for the primary query).",
    }]
    if demand["with_posting_date"]:
        facts.append({"id": "F2", "n": demand["with_posting_date"],
                      "text": f"{demand['posted_last_7_days']} of {demand['with_posting_date']} postings were posted in the "
                              f"last 7 days; median posting age is {demand['median_age_days']} days."})
    if demand["top_employers"]:
        tops = ", ".join(f"{e['employer']} ({e['postings']})" for e in demand["top_employers"][:5])
        facts.append({"id": "F3", "n": n,
                      "text": f"{demand['distinct_employers']} distinct employers; top 5 hold "
                              f"{demand['top5_employer_share_pct']}% of postings: {tops}."})
    facts.append({"id": "F4", "n": n,
                  "text": f"{comp['postings_with_disclosed_pay']} of {n} postings ({comp['disclosure_rate_pct']}%) disclose pay."})
    if comp.get("median") is not None:
        c = comp["currency"]
        facts.append({"id": "F5", "n": comp["postings_with_disclosed_pay"],
                      "text": f"Advertised annual pay: median {fmt_money(comp['median'], c)}, middle 50% "
                              f"{fmt_money(comp['p25'], c)} to {fmt_money(comp['p75'], c)} "
                              f"(from {comp['postings_with_disclosed_pay']} postings with disclosed pay)."})
    for i, s in enumerate(skills["top_skills"][:8], start=1):
        facts.append({"id": f"S{i}", "n": s["postings"],
                      "text": f"{s['skill']} is requested in {s['postings']} of {n} postings ({s['share_pct']}%)."})
    if broadened_geo:
        facts.append({"id": "G1", "n": n,
                      "text": f"Search was broadened geographically to '{broadened_geo}', so some postings are "
                              "outside the requested location."})
    for f in facts:
        f["confidence"] = confidence_for(f["n"])
    return facts

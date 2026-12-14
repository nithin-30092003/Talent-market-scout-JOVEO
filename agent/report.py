"""Render a validated MarketBrief as readable Markdown."""
from agent.schemas import MarketBrief

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "⚪ Low"}


def _money(v, cur):
    return "n/a" if v is None else f"{cur} {v:,.0f}"


def render_markdown(b: MarketBrief) -> str:
    d, c, s, r = b.demand, b.compensation, b.skills, b.recommendations
    out = [f"# Talent Market Brief: {b.role} — {b.location}", f"_Generated {b.generated_at} from live Adzuna postings._", "",
           "## Summary", b.summary, "",
           f"## Hiring outlook: **{b.hiring_outlook.rating}**", b.hiring_outlook.reason, "",
           "## Key insights", "| # | Insight | Confidence | Postings |", "|---|---|---|---|"]
    out += [f"| {i} | {ins.statement} | {_BADGE[ins.confidence]} | {ins.supporting_postings} |"
            for i, ins in enumerate(b.insights, 1)]
    out += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_job_title}"]
    if r.salary_band:
        out.append(f"- **Salary band ({r.salary_band.period}):** {_money(r.salary_band.low, r.salary_band.currency)} – "
                   f"{_money(r.salary_band.high, r.salary_band.currency)} _({r.salary_band.basis})_")
    else:
        out.append(f"- **Salary band:** {r.salary_band_note}")
    out.append(f"- **Lead the JD with:** {', '.join(r.top_skills) or 'n/a'}")
    out += [f"- {p}" for p in r.practical]

    out += ["", "## Demand & volume",
            f"- Relevant unique postings: **{d['relevant_postings']}** from {d['distinct_employers']} employers",
            f"- Posted in last 7 days: {d['posted_last_7_days']} / {d['with_posting_date']} (median age {d['median_age_days']} days)",
            f"- Top 5 employers' share: {d['top5_employer_share_pct']}%", "",
            "| Employer | Postings |", "|---|---|"]
    out += [f"| {e['employer']} | {e['postings']} |" for e in d["top_employers"][:8]]

    cur = c.get("currency") or ""
    out += ["", "## Compensation (annual, advertised)",
            f"- Postings disclosing pay: **{c['postings_with_disclosed_pay']}** ({c['disclosure_rate_pct']}%); "
            f"Adzuna-estimated salaries excluded: {c['predicted_salaries_excluded']}"]
    if c.get("median") is not None:
        out += [f"- Median: **{_money(c['median'], cur)}**",
                f"- Middle 50%: {_money(c['p25'], cur)} – {_money(c['p75'], cur)}",
                f"- Range: {_money(c['min'], cur)} – {_money(c['max'], cur)}"]
    out.append(f"- _{c['assumption']}_")

    out += ["", "## Skills (counted once per posting)", "| Skill | Postings | Share |", "|---|---|---|"]
    out += [f"| {k['skill']} | {k['postings']} | {k['share_pct']}% |" for k in s["top_skills"]]

    out += ["", "## Limitations"] + [f"- {x}" for x in b.limitations]

    n = b.run_notes
    out += ["", "## Run notes"]
    if n.questions_and_answers:
        out.append("**Clarifying questions asked:**")
        out += [f"- Q: {qa['question']}  \n  A: {qa['answer']}" for qa in n.questions_and_answers]
    else:
        out.append("- No clarifying questions were needed.")
    out += [f"- Search attempts: {n.search_attempts}; postings fetched: {n.postings_fetched}; analysed: {n.postings_analysed}",
            f"- Confidence thresholds: {n.confidence_thresholds}", "", "**Queries run:**"]
    out += [f"- attempt {q['attempt']}: `{q['what']}` in {q.get('where') or 'whole country'} ({q['country']}) → {q['fetched']}"
            + (f" (error: {q['error']})" if q.get("error") else "") for q in n.queries]
    if n.assumptions:
        out += ["", "**Assumptions & steps:**"] + [f"- {a}" for a in n.assumptions]
    if n.errors:
        out += ["", "**Errors handled:**"] + [f"- {e}" for e in n.errors]

    out += ["", f"## Source postings ({len(b.sources)})", "| Title | Employer | Location | Posted | Salary |", "|---|---|---|---|---|"]
    out += [f"| [{(p.title or '').replace('|', '/')}]({p.url}) | {p.employer or ''} | {p.location or ''} | "
            f"{(p.created or '')[:10]} | {p.salary or '—'} |" for p in b.sources]
    return "\n".join(out) + "\n"

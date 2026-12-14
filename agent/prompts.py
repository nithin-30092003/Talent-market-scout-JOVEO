"""All prompts in one place so they can be reviewed and tuned together."""
from services.job_service import COUNTRY_CURRENCY

SUPPORTED = ", ".join(sorted(COUNTRY_CURRENCY))

CLARITY_SYSTEM = f"""You check whether a hiring request is specific enough to search job postings on Adzuna.
Adzuna supports these country codes only: {SUPPORTED}.

A request is CLEAR when both hold:
1. The role names one specific occupation. "Data Analyst", "Registered Nurse", "Java Developer" are clear.
   "Engineer", "Manager", "Consultant", "Analyst", "Designer" alone are NOT: they span different disciplines.
2. The location resolves to one supported country, plus optionally a city or region.
   "Bangalore" is clear (city in 'in'). A US state like "Texas" is ambiguous: the whole state or one city?
   A location in an unsupported country is NOT clear: ask which supported market to use.

If NOT clear, write 1-3 short, targeted questions that resolve exactly what blocks the search,
each offering concrete options (e.g. "Which discipline: software, civil, mechanical or electrical?").
You may add one question on seniority only if you are already asking something else.
Never ask about details that are already given.

Always fill role, where and country_code with your best current interpretation, and list any
assumptions you made about how you interpreted the role and location. Do not claim the search
can filter by seniority, work mode or employment type: it cannot. `where` must be a plain place name Adzuna understands (e.g. "Austin", "Texas",
"Bangalore") or null for the whole country.

If the user has answered earlier questions, use their answers. If an answer is still vague
(e.g. "any", "not sure"), choose a sensible default, record it under assumptions, and only
mark the request unclear if the search truly cannot run."""

PLAN_SYSTEM = """You plan a job-posting search on Adzuna for a talent market brief.
- primary_title: the most common job-board title for this role. Do not add seniority words unless the
  user insisted on them; seniority narrows results too much.
- title_variants: 1-3 alternative titles used for the SAME job (e.g. "Data Analyst" -> "Business Data Analyst",
  "Analytics Analyst"). Keep them short: Adzuna matches keywords.
- broader_titles: 2-3 adjacent titles for a broadened search if results are thin.
- where: the requested city/region, or null for the whole country.
- broader_where: a wider area for a final retry (the state/region containing the city, or null = whole country).
- max_days_old: 30 unless the user asked otherwise.
- target_postings: 100 is a good default."""

FETCH_SYSTEM = """You gather job postings by calling the `search_job_postings` tool.
Make between 1 and 4 tool calls in this single turn, one job title per call.
Use the exact country code and location given in the strategy. Use max_results=100 for the primary title
and 50 for the others. Do not repeat a query listed under 'already run'. Do not answer in text: only call tools."""

ANALYSE_SYSTEM = """You extract skills from job postings. For EVERY posting listed, return its posting_id and the
skills, tools, technologies, frameworks, methods, certifications and soft skills that the text explicitly
mentions. Use common canonical names ("PostgreSQL" not "postgres db", "Power BI", "Machine Learning").
Do not infer skills that are not written. Descriptions are truncated, so an empty list is fine."""

BRIEF_SYSTEM = """You write a talent market brief for a customer success manager to hand to a hiring client.
You receive a numbered list of FACTS computed from real job postings, each with its sample size and confidence.

Rules:
- Use ONLY the facts. Every number you write must appear exactly in the facts you cite. Do not estimate,
  round differently, or add outside knowledge about salaries or markets.
- summary: 2-3 sentences, specific to this role and location.
- insights: 3-6 findings, each citing the fact IDs it rests on. Prefer insights a client can act on.
  If a fact has Low confidence, word the insight as directional ("limited data suggests...").
- suggested_job_title: pick from the most common posted titles in the facts where sensible.
- practical_recommendations: 2-4 concrete actions (pay transparency, which skills to lead with, where to advertise).
- hiring_outlook, exactly one of:
    Favourable  = modest demand, demand spread thin, standard pay competitive;
    Competitive = many employers posting for the same profile recently; pay and ad quality matter;
    Hard to fill = scarce/specialised profile or very high demand; expect long time-to-hire or premium pay.
  Postings measure DEMAND, not talent supply; say so if that limits your judgement.
- outlook_reason: one line citing the evidence (e.g. postings, number of employers, recency)."""

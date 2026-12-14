"""The jobs API exposed to the LLM as a LangChain tool.

The model sees only the docstring + typed args, and decides which queries to run.
The tool returns postings to the graph (via the ToolMessage artifact) and a short
text summary to the model, so the model never has to read hundreds of postings.
"""
from langchain_core.tools import tool

from services.job_service import search_jobs


@tool(response_format="content_and_artifact")
def search_job_postings(
    what: str,
    country: str,
    where: str | None = None,
    max_days_old: int = 30,
    max_results: int = 100,
):
    """Search real job postings on Adzuna.

    Args:
        what: Job title or keywords, e.g. "data analyst". One title variant per call.
        country: Two-letter Adzuna country code: gb, us, in, au, ca, de, fr, nl, sg, ...
        where: City, region or state within the country, e.g. "Bangalore" or "Texas".
            Omit to search the whole country.
        max_days_old: Only postings from the last N days.
        max_results: Maximum postings to fetch for this query (50 per page).
    """
    res = search_jobs(what=what, country=country, where=where,
                      max_days_old=max_days_old, max_results=max_results)
    summary = (f"query='{what}' where='{where or country.upper()}': fetched {len(res.postings)} "
               f"of {res.total_available} available")
    if res.error:
        summary += f" (error: {res.error})"
    return summary, {"postings": res.postings, "total_available": res.total_available,
                     "error": res.error, "query": {"what": what, "where": where, "country": country,
                                                   "max_days_old": max_days_old}}

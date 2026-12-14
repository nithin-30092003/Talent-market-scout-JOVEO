# Talent Market Scout: technical write-up

## Architecture
The agent is one LangGraph `StateGraph` with 12 nodes over a typed `AgentState`. The README has the
diagram and a field-by-field explanation. I split the work by **who is trustworthy for what**:

- **The LLM decides and writes.** It judges whether the request is clear, plans the titles, chooses the tool calls, extracts skills from free text, and words the brief.
- **Python counts and checks.** It removes duplicates, filters for relevance, normalises salaries, computes percentiles and skill shares, and assigns confidence tags.

`merge` turns the statistics into a numbered facts table, with each fact's sample size and confidence.
`write_brief` makes the LLM cite fact IDs, then copies the counts and confidence from the cited facts
into each insight. If the LLM writes a number that isn't in the facts it cites, that sentence is
replaced by the facts. This is what makes "every number traces back to real postings" hold by
construction rather than by hoping the prompt is followed.

The two required decisions are conditional edges with pure routing functions (`agent/routing.py`), so
they are easy to test:
1. **Is the request clear?** `route_after_clarity` sends the run to `plan_search` or to `clarify`.
2. **Are there enough postings?** `route_after_collect` either sends the run to `broaden` (fewer than 30 postings and fewer than 2 retries used), or fans out with `Send` to one `analyse_batch` per batch, which run in parallel. If there are no postings, it goes straight to `merge`.

Retry 1 uses adjacent titles; retry 2 widens the location. Geographic widening is reported in the brief.

The state uses reducers on purpose:
- Logs (`qa_log`, `search_log`, `notes`, `errors`) and `batch_results` are append-only. Parallel batches write `batch_results` at the same time and must not overwrite each other.
- `postings` is overwritten, because each `collect` step returns the full deduplicated set.

## Human-in-the-loop
The pause is in `clarify`, after the LLM has judged the request ambiguous and **before** any API call, so
no searches are wasted on a guess. `clarify` calls `interrupt({"questions": [...]})`, and the
`MemorySaver` checkpointer saves the run under its `thread_id`. The UI or CLI shows the questions and
calls `graph.invoke(Command(resume=answers), same_config)`. LangGraph loads the checkpoint and re-runs
`clarify` from the top; this time `interrupt()` returns the answers. Nothing before `interrupt()` has side
effects, so the re-run is safe.

The answers are added to `request`, and the graph goes **back to `assess_clarity`**, because answers can
themselves be vague ("not sure"). After two rounds the agent stops asking, proceeds on stated
assumptions, and records them in the run notes. The Streamlit app keeps the compiled graph in
`st.cache_resource` and the `thread_id` in session state, so the resume reaches the same paused run.

## Failure modes (honest)
- **Thin evidence.** Adzuna truncates descriptions to about 500 characters, so skills are under-counted. In markets like India, pay disclosure is often below 10%, so the salary band is frequently *omitted* (the agent says so rather than inventing one).
- **Salary period is a heuristic** based on the amount per currency. Unusual pay, such as a low annual stipend, can be misclassified.
- **The relevance filter** (every keyword of a searched title must be in the posting title) can drop valid postings with unusual titles, and can keep wrong ones such as "Data Analyst Intern" for a senior search. The agent does not filter by seniority.
- **The LLM can misjudge clarity**: it may ask about requests that are clear enough, or accept ambiguous ones. The hiring outlook is a judgement on demand-side signals only, since postings show demand, not talent supply.
- **The model may still lean on outside knowledge** in non-numeric wording. The number guard only catches numbers.
- **Search depth is capped** by Adzuna rate limits: at most 4 queries per attempt and 100 results per query.
- **In-memory checkpointer and store**: paused runs and preferences are lost when the app restarts.

## What's next
1. A second pause to approve or edit the search plan before fetching.
2. A SQLite or Postgres checkpointer and store, so pauses and preferences survive restarts and deploys.
3. Fetch full job descriptions, where the source's terms allow, to improve skill coverage; add a seniority classifier.
4. Add more providers and cross-source deduplication; dated exchange rates from a cited source, for currency conversion.
5. Trends over time (week-on-week posting volume), and an evaluation set of hand-labelled postings to measure skill-extraction accuracy.

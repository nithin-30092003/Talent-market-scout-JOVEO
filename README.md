# Talent Market Scout Agent

A human-in-the-loop agent built with **LangGraph** and **LangChain** that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed talent market brief: how many jobs are open,
what they pay, which skills employers want, and how hard the role will be to hire. It uses live
postings from the [Adzuna API](https://developer.adzuna.com/).

The output is a validated **Pydantic** `MarketBrief`, delivered as JSON and Markdown, that a customer
success manager can hand to a client. Every number in it is computed in Python from real postings,
and the source postings are listed at the end of the brief.

## Features
- **Explicit LangGraph `StateGraph`** with a typed state (`agent/state.py`) and two routing decisions as conditional edges.
- **Clarifying pause**: `interrupt()` pauses the run and `Command(resume=...)` continues it on the same `thread_id`, using a `MemorySaver` checkpointer.
- **Tool calling**: Adzuna is exposed as a LangChain `@tool`, bound to the model with `bind_tools`. The model picks the queries, and code-level guardrails check its choices.
- **Broadening loop**: if too few postings are found, the agent retries with adjacent titles, then a wider location, at most twice.
- **Parallel batch analysis**: batches are dispatched with LangGraph's `Send` API, which handles more than 200 postings without overflowing the context window.
- **Deterministic statistics**: deduplication, salary normalisation, percentiles, skill counts (each skill counted once per posting, with spelling variants merged) and confidence tags are all computed in Python.
- **Structured output** through `with_structured_output(PydanticModel)`, with a retry and an optional fallback model.
- **Number guard**: if a sentence written by the LLM contains a number that isn't in the facts it cites, that sentence is replaced by the facts themselves.
- **Graceful failure**: every LLM or API call has a fallback, so failures degrade the brief instead of crashing the run.
- **Long-term memory** (stretch goal): a LangGraph `Store` remembers the user's currency across runs.
- **Streamlit UI** that handles the pause, plus a CLI runner.

## Architecture

```mermaid
flowchart TD
    START --> intake --> assess_clarity
    assess_clarity -- clear --> plan_search
    assess_clarity -- unclear --> clarify["clarify ⏸ interrupt()"]
    clarify -- "Command(resume=answers)" --> assess_clarity
    plan_search --> fetch_agent["fetch_agent (LLM picks tool calls)"]
    fetch_agent -- tool calls --> tools["tools (ToolNode → Adzuna)"]
    fetch_agent -- none new --> collect
    tools --> collect["collect (dedupe + relevance)"]
    collect -- "too few & retries < 2" --> broaden --> fetch_agent
    collect -- "enough / retries used: Send × N" --> analyse_batch["analyse_batch (parallel)"]
    collect -- "0 postings" --> merge
    analyse_batch --> merge["merge (all statistics)"] --> write_brief["write_brief (structured output)"] --> render --> END
```

| Node | Responsibility | LLM? |
|---|---|---|
| `intake` | Cleans the request; fills the currency from the long-term `Store` | no |
| `assess_clarity` | Decides whether the request is searchable → `ClarityAssessment` (questions, role, country, location, assumptions) | yes |
| `clarify` | **Pauses** with 1–3 questions via `interrupt()`; writes the answers into the request | no |
| `plan_search` | Produces a `SearchPlan`: title variants, adjacent titles, location, wider location, date range | yes |
| `fetch_agent` | The model emits `search_job_postings` tool calls. Guardrails fix the country, cap volume and drop repeated queries | yes |
| `tools` | LangGraph `ToolNode` runs the Adzuna tool | no |
| `collect` | Merges results, dedupes (by id, then by title, employer and location), drops unrelated titles | no |
| `broaden` | Increments `search_attempt`. Retry 1 uses adjacent titles; retry 2 widens the location | no |
| `analyse_batch` | One per batch, run in parallel via `Send`; extracts skills per posting → `BatchSkills` | yes |
| `merge` | Computes demand, pay and skills statistics and builds a numbered **facts table** | no |
| `write_brief` | The LLM writes a `BriefDraft` citing fact IDs; Python attaches the counts and confidence and assembles the `MarketBrief` | yes |
| `render` | Writes the Markdown; saves the currency preference to the `Store` | no |

### State schema (`agent/state.py`)
| Field | Purpose |
|---|---|
| `request` | Role, location, seniority, work mode, currency, notes, plus `clarifications` added after the pause |
| `user_id` | Namespace key for long-term preferences in the `Store` |
| `clarity` | Latest `ClarityAssessment`; `is_clear` drives routing decision 1 |
| `clarification_round` | Number of pauses so far (capped at 2, so vague answers can't loop forever) |
| `qa_log` *(append)* | Every question and answer, reported in the run notes |
| `search_plan` | The `SearchPlan` |
| `search_attempt` | 0 = first fetch, 1–2 = broadening retries; drives routing decision 2 |
| `search_log` *(append)* | Every query: arguments, number fetched, error |
| `messages` *(add_messages)* | Tool-calling messages (AIMessage → ToolMessages) |
| `postings` | Unique, relevant postings (overwritten after each dedupe) |
| `total_available` | Adzuna's own match count for the primary query |
| `batch_results` *(append)* | Output of each parallel batch, merged by `merge` |
| `stats` | All computed statistics and the facts table |
| `brief` / `brief_markdown` | Final outputs |
| `notes` / `errors` *(append)* | Assumptions, limitations and handled failures, reported in the run notes |

### Why the LLM doesn't produce the numbers
The brief must be traceable. The LLM interprets the request, chooses searches, extracts skills from text,
and words the brief. Python does all counting and statistics. `merge` builds facts such as
`S1 [n=31, High]: SQL is requested in 31 of 50 postings (62.0%)`. The LLM can only cite fact IDs, each
insight's `confidence` and `supporting_postings` are copied from the cited facts, and any number not
found in the cited facts is rejected.

### Confidence thresholds
- **High:** at least 30 supporting postings.
- **Medium:** 10–29 supporting postings.
- **Low:** fewer than 10; directional only.

Thirty is the usual minimum for a stable median or quartile. Below 10, a single employer can swing the
result. An insight that cites several facts takes the weakest of their confidences.

### Salary handling
- Adzuna's own salary estimates (`salary_is_predicted=1`) are **excluded**, because the employer didn't disclose that pay.
- Postings with no salary are excluded. They are never counted as zero.
- The pay period is inferred from the amount for each currency (for example, 15 GBP must be hourly) and converted to annual pay: hourly × 2080 hours, monthly × 12. The assumption is printed in the brief.
- Pay stays in the market's currency. If the user asks for a different currency, the brief says so instead of applying an exchange rate with no source.

## Setup

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then fill in the keys
```

`.env` needs:
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: free at https://developer.adzuna.com/
- `LLM_PROVIDER`, which is `anthropic`, `openai` or `google_genai`
- `LLM_MODEL`
- the matching key: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` or `GOOGLE_API_KEY`
- optionally `LLM_FALLBACK_MODEL`

Tuning values:
- `MIN_POSTINGS` (default 30)
- `MAX_BROADEN_RETRIES` (default 2)
- `MAX_POSTINGS` (default 400)
- `ANALYSIS_BATCH_SIZE`

## Run

**Web UI**
```bash
streamlit run app.py
```

**CLI** (asks clarifying questions in the terminal)
```bash
python run.py --role "Data Analyst" --location "Bangalore" --seniority Mid-level --currency INR
python run.py --role "Engineer" --location "Texas" --save samples/ambiguous_request
```

**Tests** (fake LLM and mocked Adzuna; no keys or network needed)
```bash
pytest -q
```
The tests cover:
- a clear request skipping the pause
- an ambiguous request pausing and resuming on the same thread
- vague answers capped at two rounds
- broadening limited to two retries
- more than 200 postings being batched
- LLM outage and API failure handled
- the number guard
- deduplication
- salary periods
- merging skill variants
- retries on rate limits and timeouts
- schema validation

## Samples
`samples/` holds two real runs. Each has the brief (`.json` and `.md`) and a `_transcript.json` with the
questions asked and the answers given.
- `clear_request`: Data Analyst, Bangalore. Goes straight through.
- `ambiguous_request`: Engineer, Texas. Triggers the clarifying pause.

## Project structure
```
app.py                  Streamlit UI
run.py                  CLI runner
config/settings.py      environment configuration
agent/
  state.py              typed graph state
  graph.py              StateGraph wiring
  nodes.py              node functions
  routing.py            conditional-edge functions (the two decisions + Send fan-out)
  prompts.py            all prompts
  schemas.py            Pydantic models (LLM outputs + MarketBrief)
  llm.py                provider-agnostic model factory, retry/fallback
  report.py             Markdown renderer
tools/adzuna_tool.py    @tool exposed to the model
services/
  job_service.py        Adzuna HTTP client (pagination, backoff, timeouts)
  data_cleaner.py       dedupe + relevance filter
  salary_normalizer.py  period inference, annualisation, percentiles
  market_analyzer.py    demand, pay and skills stats; facts; confidence
tests/                  pytest suite with a fake LLM and mocked API
docs/technical-writeup.md
```

## Known limitations
- **Truncated descriptions.** Adzuna returns only about 500 characters of each description, so skills mentioned later in an ad are missed. Skill shares are a lower bound.
- **Sparse salaries.** Pay disclosure is low in some markets. For example, in India only a few of every 50 postings disclose pay. The brief then omits the salary band rather than inventing one.
- **Guessed pay period.** It is inferred from the amount. A very low annual salary could be misread as monthly.
- **Demand, not supply.** Postings measure employer demand, not how much talent is available. The hiring outlook is the LLM's judgement on demand-side signals.
- **No currency conversion**, as described under salary handling.
- **Short memory.** `MemorySaver` and `InMemoryStore` live in process memory: paused runs and preferences are lost when the app restarts. A production version would use a Postgres or SQLite checkpointer and store.
- **One source.** The agent uses a single jobs provider, Adzuna, and only the countries Adzuna supports.
- **Simple relevance filter.** It keeps postings whose title contains every keyword of a searched title. Unusual titles for the same job can be dropped.

# Talent Market Scout Agent

A LangGraph agent that turns a short hiring request like **"Data Analyst, Bangalore"** or **"Engineer, Texas"** into a market brief a customer success manager can hand to a client. The brief covers how many jobs are open, what they pay, which skills employers ask for and how hard the role will be to hire.

- It **asks clarifying questions** only when the request is ambiguous. It pauses with `interrupt()` and resumes with `Command(resume=...)` on the same `thread_id`.
- It pulls **live job postings from the Adzuna API** through a LangChain `@tool`. The model decides how to call the tool.
- It **computes every number in Python**. The LLM extracts skills and writes the prose; that's all it does. Each insight carries its posting count, a confidence tag and the Adzuna posting ids behind it.

## The graph

```mermaid
flowchart TD
  START([start]) --> intake
  intake --> assess_clarity
  assess_clarity -- "unclear" --> clarify["clarify<br/>interrupt()"]
  clarify --> assess_clarity
  assess_clarity -- "clear" --> plan_search
  plan_search --> approve_plan["approve_plan<br/>interrupt(), skipped with --auto-approve"]
  approve_plan --> fetch_agent["fetch_agent<br/>LLM + bind_tools"]
  fetch_agent -- "tool calls" --> tools["tools<br/>ToolNode(search_jobs)"]
  tools --> fetch_agent
  fetch_agent -- "done" --> dedupe_filter
  dedupe_filter -- "too_few (max 2 retries)" --> broaden
  broaden --> fetch_agent
  dedupe_filter -- "enough" --> prepare_batches
  prepare_batches -- "Send × N" --> analyse_batch
  analyse_batch --> merge_results
  prepare_batches -. "no postings" .-> merge_results
  merge_results --> write_brief --> END([end])
```

The diagram generated from the compiled graph (`get_graph().draw_mermaid()`) is in [docs/graph.md](docs/graph.md).

**The two routing decisions are conditional edges in the graph, not logic hidden inside a node:**

| Decision | Function | Routes |
|---|---|---|
| Is the request clear? | `route_clarity` | `clear` → `plan_search` (no pause) · `unclear` → `clarify` (pause). Max 2 rounds, then an explicit assumption is logged. |
| Are there enough postings? | `route_enough_postings` | `enough` (≥ 30) → analysis · `too_few` → `broaden` → fetch again. Max 2 retries, then it continues and says so. |

The other two conditional edges are plumbing. One is the standard tool loop (`fetch_agent` ⇄ `ToolNode`, capped at 6 calls per round). The other is the `Send` fan-out that runs one `analyse_batch` per 200 postings in parallel.

## State (`scout/state.py`)

| Field | Type | What it holds |
|---|---|---|
| `raw_request` | str | The request exactly as typed |
| `user_id` | str | Key for remembered preferences in the LangGraph Store |
| `auto_approve` | bool | Skip the plan-approval pause |
| `preferences` | dict | Country and currency remembered from earlier runs (Store) |
| `parsed` | `ParsedRequest` | Role, location, country code, seniority, work mode, currency |
| `clarity` | `ClarityCheck` | The latest LLM verdict: `is_clear`, ambiguities, 1–3 questions, fallback assumptions |
| `clarify_rounds` | int | Number of pauses so far, capped at 2 |
| `qa_log` | list | Every question round and the user's answer |
| `assumptions` | list[str] | Assumptions the agent made itself, e.g. after a vague answer |
| `search_plan` | `SearchPlan` | Title variants, country, `where`, `max_days_old`, target count, currency |
| `messages` | `add_messages` | The model ⇄ `search_jobs` conversation for the current fetch round |
| `tool_calls_used` | int | Tool calls in this round, capped at 6 |
| `postings_fetched` | int | Raw postings returned by Adzuna, before dedupe |
| `postings` | list[dict] | Deduped, relevant postings (slimmed Adzuna records) |
| `fetch_retries` | int | Broaden-and-refetch rounds, capped at 2 |
| `batch_results` | `operator.add` | One result per parallel batch, appended by the reducer |
| `analysis` | dict | Merged numbers: demand, salary, skills, outlook signals |
| `brief` | `MarketBrief` | The final structured brief |
| `warnings` | `operator.add` | API errors, low data, caps hit. These go into `run_notes` |

The checkpointer is `MemorySaver`, so a paused run waits in memory under its `thread_id`. Resuming it with the same `thread_id` continues from the paused node, even from a new graph object (this is tested).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

Fill in `.env`:
- an **Adzuna** key (free from developer.adzuna.com): `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`
- **one LLM key**. The default is Gemini (`GOOGLE_API_KEY`). To use Claude or OpenAI, set `LLM_PROVIDER` and `LLM_MODEL` (examples are in `.env.example`). `FALLBACK_MODEL` is used when the main model fails or returns malformed output.

## Run

```bash
# clear request: goes straight through
python -m scout "Data Analyst, Bangalore" --auto-approve

# ambiguous request: the agent pauses with questions, you answer, it resumes on the same thread
python -m scout "Engineer, Texas" --auto-approve

# without --auto-approve you also get to approve or edit the search plan before any API call
python -m scout "Product Manager, Pune"

# web UI
streamlit run app.py

# tests (no network, fake LLM)
pytest -q
```

| Flag | Effect |
|---|---|
| `--auto-approve` | Skip the plan-approval pause |
| `--thread-id ID` | Choose the checkpoint thread id (default: random) |
| `--user-id ID` | Key for remembered country/currency (default: `default`) |
| `--out DIR` | Output folder (default: `outputs/<timestamp>/`) |
| `--persist` | Use a SQLite checkpointer (`.cache/checkpoints.db`) instead of `MemorySaver`. You can quit at a question and later run `python -m scout --persist --thread-id ID` to answer and continue |
| `--transcript FILE` | Save a timed JSON transcript of the session (used to replay real runs in the demo video) |

Each run writes `brief.json`, `brief.md` and `questions.json` (the questions asked and your answers).

**Samples:** `samples/clear_data_analyst_bangalore/` and `samples/ambiguous_engineer_texas/` are real runs against the live API, made with:

```bash
python -m scout "Data Analyst, Bangalore" --auto-approve --out samples/clear_data_analyst_bangalore
python -m scout "Engineer, Texas" --auto-approve --out samples/ambiguous_engineer_texas
```

## Design decisions

- **Numbers in code, words from the LLM.** `analysis/` computes counts, shares, medians and percentiles. The brief writer receives *facts* that already contain the formatted numbers. If a sentence the LLM writes contains a number that isn't in its fact, the sentence is replaced with a template (`sentence_is_grounded`). That's how every number traces back to postings.
- **Salary normalisation.** Adzuna-predicted salaries (`salary_is_predicted == "1"`) are excluded. The pay period is detected from the text ("per hour", "LPA", ...) or else from the size of the number (a US "salary" of 25 is hourly, an INR value under ₹1L is monthly), then converted to annual. Impossible values and Tukey outliers are dropped. The brief reports the median, the middle 50% (p25–p75) and the share of postings that disclose pay. With fewer than 5 disclosed salaries there's no band; the brief says so instead.
- **Skills.** The LLM lists skills per posting, in batches of 25. Code then merges spellings (canonical map plus case/punctuation folding: Postgres = PostgreSQL, JS = JavaScript, PowerBI = Power BI) and **counts each skill once per posting**. If the LLM fails, keyword matching takes over, so no posting is silently dropped.
- **Confidence** (`constants.py`): High = 30+ postings, Medium = 10–29, Low = under 10. Pay is capped at Medium when the middle-50% range is wider than 80% of the median.
- **Hiring outlook** is a rule over four signals computed in code: volume ≥ 90, ≥ 50% posted in the last 30 days, ≥ 25 distinct employers, and a wide pay spread. Each signal adds a point: 0–1 → Favourable, 2 → Competitive, 3–4 → Hard to fill. The LLM only writes the one-line reason.
- **The model drives the tool.** `search_jobs` is bound with `bind_tools`, and the model picks the title variants, pages and arguments. `ToolNode` executes the calls. The tool uses `response_format="content_and_artifact"`: the model reads a short summary, and the postings travel in the artifact, so the model's context stays small.
- **Robust by default.** The tool retries 429s, timeouts and 5xx with exponential backoff (honouring `Retry-After`). On failure it returns a clean error message instead of raising, and the error ends up in `run_notes`. Every LLM call goes through `with_structured_output` + validation + `with_retry` + `with_fallbacks`, and each node has a non-LLM fallback (naive parse, run the plan directly, keyword skills, template sentences). Even a full LLM outage produces a brief (tested).
- **Bounded loops.** Clarify: max 2 rounds. Broaden: max 2 retries. Tool calls: max 6 per round. Postings analysed: max 600, most recent first.
- **Long-term memory.** A LangGraph `Store` (SQLite-backed, in `.cache/store.db`) remembers each user's country and currency. A later "Data Analyst, Pune" therefore defaults to India even if the LLM can't tell.
- **Cost.** One structured call per graph step, plus skills in batches of 25 postings. Adzuna responses are cached to disk with `SCOUT_CACHE=1`.

## Known limitations

**Mitigated in code:**
- **Pay period.** Hourly, monthly or annual is read from the text first, then from the size of the number. A value that could honestly be either annual or monthly, with no clue in the text (e.g. INR 2,00,000: 2 LPA, or 2 lakh a month?), is **left out of the band and counted** in the run notes instead of being guessed.
- **Relevance filter.** It's title-based, with common abbreviations expanded (SDE, SWE, BI, PM...) and an LLM check for up to 120 borderline titles per round.
- **Paused runs.** `MemorySaver` (the default) keeps paused runs in memory only. `--persist` switches to a SQLite checkpointer, so a run paused at a question survives the process exiting (tested).

**Not solvable with this data source; stated in every brief instead:**
- **Skills are undercounted.** Adzuna's API returns description snippets of a few hundred characters, not full job descriptions, and scraping the full pages isn't allowed. Skill shares are therefore lower bounds, and every brief says so.
- **Indian pay is often undisclosed.** Many Indian postings don't state pay, and Adzuna's own estimates are rightly excluded. Bands for Indian roles can rest on a small sample; below 5 disclosed salaries there is no band, and confidence drops.
- **Outlook is demand-only.** Adzuna has no candidate-supply data, so "Hard to fill" means many employers are competing, not a measured shortage. Every brief notes this.
- **Postings with unusual titles** for the right job can still be dropped by the title filter.

## Layout

```
scout/
  __main__.py      CLI
  graph.py         StateGraph wiring, checkpointer, Store, Mermaid export
  state.py         ScoutState (typed, commented field by field)
  models.py        Pydantic models for every LLM output and the MarketBrief
  constants.py     every threshold, with the reason for its value
  prompts.py       all prompt text
  llm.py           init_chat_model + structured output + retry/fallback
  tools/adzuna.py  search_jobs @tool
  nodes/           understand.py · search.py · analyse.py · brief.py
  analysis/        salary.py · skills.py · demand.py · outlook.py
  render.py        Markdown rendered from the MarketBrief JSON
app.py             Streamlit UI
tests/             pytest (respx-mocked Adzuna, fake LLM)
docs/              graph.md, EXPLAIN.md
samples/           two real runs
```

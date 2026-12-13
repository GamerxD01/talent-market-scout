<div align="center">

# 🔎 Talent Market Scout Agent

**Type a hiring request. Get an evidence-backed market brief in about a minute.**

A LangGraph agent that asks clarifying questions only when it has to, pulls **live job postings** from Adzuna,
computes every number in code, and writes a brief a customer success manager can hand to a client.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C)
![Human in the loop](https://img.shields.io/badge/human--in--the--loop-interrupt()%20%2B%20Command(resume)-F59E0B)
![Pydantic](https://img.shields.io/badge/output-Pydantic%20v2-E92063?logo=pydantic&logoColor=white)
![Tests](https://img.shields.io/badge/tests-43%20passing-2DD4BF)

<a href="docs/media/demo_720p.mp4"><img src="docs/media/cover.jpg" width="820" alt="Watch the 2:45 demo video"></a>

**▶ [Watch the 2:45 demo](docs/media/demo_720p.mp4)** · [Quick start](#-quick-start) · [How it works](#-how-it-works) · [Sample output](#-what-you-get) · [Design decisions](#-design-decisions) · [Limitations](#-honest-limitations)

</div>

---

## ✨ At a glance

| | |
|---|---|
| **Input** | `"Data Analyst, Bangalore"` or `"Engineer, Texas"` |
| **Asks you questions?** | Only when the request is ambiguous ("Engineer" of what? Which part of Texas?), at most 2 rounds, then it logs an assumption |
| **Data** | Live Adzuna postings via a LangChain `@tool` the model calls itself |
| **Output** | `brief.json` (Pydantic `MarketBrief`) + `brief.md`: demand, pay band, top skills, hiring outlook, confidence tags, posting ids as evidence |
| **Speed** | About 35 s for a clear request, about 60 s with a clarifying pause (live runs) |
| **LLM** | Any `init_chat_model` provider: Gemini (default), Claude or OpenAI, with a fallback model |

<details>
<summary><b>Real result</b> for <code>"Engineer, Texas"</code> (click to expand)</summary>

The agent paused and asked:

> 1. Which kind of engineer? (software, civil, mechanical, electrical)
> 2. Which city in Texas are you targeting? (Austin, Houston, Dallas)

Answer: *Software engineer | Austin*. It resumed on the same thread and produced:

| Insight | Confidence | Postings |
|---|---|---|
| 182 relevant open postings; 71% posted in the last 7 days, median age 3.1 days | High | 182 |
| 86 employers hiring; most active: Oracle (22), Visa (16), Amazon (8), Charles Schwab (8), Accenture (6) | High | 60 |
| Median disclosed pay **$169k**; middle 50% **$143k – $184k** | High | 44 |
| Only 28% of postings state pay; 132 Adzuna-estimated salaries excluded | High | 182 |
| Top skills: Java (24%), .NET (11%), Google Cloud (10%), React (10%), SQL (8%) | Medium | 62 |

**Hiring outlook: Hard to fill.** Full files: [`samples/ambiguous_engineer_texas/`](samples/ambiguous_engineer_texas/)
</details>

---

## 🚀 Quick start

```bash
git clone https://github.com/GamerxD01/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                 # macOS/Linux: cp .env.example .env
```

Put two things in `.env`:

| Key | Where to get it |
|---|---|
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free at [developer.adzuna.com](https://developer.adzuna.com) |
| `GOOGLE_API_KEY` *(default)* | or set `LLM_PROVIDER=anthropic` / `openai` and that provider's key (examples in `.env.example`) |

Then run it:

```bash
python -m scout "Data Analyst, Bangalore" --auto-approve   # clear request: straight through
python -m scout "Engineer, Texas" --auto-approve           # ambiguous: it asks, you answer, it resumes
python -m scout "Product Manager, Pune"                    # also lets you approve or edit the search plan
streamlit run app.py                                       # web UI
pytest -q                                                  # 43 tests, no network, fake LLM
```

Each run saves `outputs/<timestamp>/brief.json`, `brief.md` and `questions.json`.

<details>
<summary><b>All CLI flags</b></summary>

| Flag | Effect |
|---|---|
| `--auto-approve` | Skip the plan-approval pause |
| `--thread-id ID` | Checkpoint thread id (default: random) |
| `--user-id ID` | Key for remembered country/currency (LangGraph Store) |
| `--out DIR` | Output folder (default `outputs/<timestamp>/`) |
| `--persist` | SQLite checkpointer: quit at a question, later run `python -m scout --persist --thread-id ID` to answer and continue |
| `--transcript FILE` | Save a timed JSON transcript of the session |

</details>

---

## 🧠 How it works

<img src="docs/media/graph_tour.gif" width="820" alt="The graph, with one run travelling through it">

```mermaid
flowchart LR
  START([start]) --> intake --> assess_clarity{clear?}
  assess_clarity -- unclear --> clarify["clarify<br/><i>interrupt()</i>"] --> assess_clarity
  assess_clarity -- clear --> plan_search --> approve_plan["approve_plan<br/><i>interrupt(), optional</i>"]
  approve_plan --> fetch_agent["fetch_agent<br/>LLM + bind_tools"]
  fetch_agent -- tool calls --> tools["ToolNode<br/>search_jobs"] --> fetch_agent
  fetch_agent --> dedupe_filter{enough?}
  dedupe_filter -- "too few (max 2)" --> broaden --> fetch_agent
  dedupe_filter -- enough --> prepare_batches -- "Send × N" --> analyse_batch --> merge_results --> write_brief --> END([end])
```

| Step | What happens | LLM? |
|---|---|---|
| **1. Understand** | `assess_clarity` returns a Pydantic `ClarityCheck`. If unclear, `clarify` calls `interrupt()`; you answer and `Command(resume=...)` continues the **same thread**. Max 2 rounds, then a logged assumption. | Structured output |
| **2. Plan** | `plan_search` returns a `SearchPlan` (title variants, country, city, recency). Optional approval pause. | Structured output |
| **3. Fetch** | The model, with `search_jobs` bound via `bind_tools`, decides the searches; `ToolNode` runs them (max 6 calls per round). | Tool calling |
| **4. Enough?** | Dedupe (Adzuna id + title/company/location) and a title relevance filter. Under 30 postings → `broaden` (wider titles, city → state → country, older postings), at most twice. | Only for borderline titles |
| **5. Analyse** | Postings are split into batches of 200 and run **in parallel with `Send`**; an `operator.add` reducer joins them. | Skill extraction only |
| **6. Write** | Facts with numbers are built in code; the LLM writes the sentences; any sentence with a number not in its fact is replaced by a template. | Prose only |

The two routing decisions are **conditional edges in the graph** (`route_clarity`, `route_enough_postings`) with their caps inside the routers, not logic hidden inside a node. The compiled graph's own export is in [docs/graph.md](docs/graph.md).

<table>
<tr>
<td width="50%"><img src="docs/media/hitl.jpg" alt="The clarifying pause in a real run"><br/><sub><b>Human in the loop:</b> the real "Engineer, Texas" run pausing at <code>interrupt()</code> and resuming with <code>Command(resume=...)</code>.</sub></td>
<td width="50%"><img src="docs/media/state.jpg" alt="The typed state"><br/><sub><b>Typed state:</b> one <code>ScoutState</code>, every field commented, checkpointed per <code>thread_id</code> by <code>MemorySaver</code>.</sub></td>
</tr>
</table>

<details>
<summary><b>The state, field by field</b> (<code>scout/state.py</code>)</summary>

| Field | Type | What it holds |
|---|---|---|
| `raw_request` | str | The request exactly as typed |
| `user_id` | str | Key for remembered preferences in the LangGraph Store |
| `auto_approve` | bool | Skip the plan-approval pause |
| `preferences` | dict | Country and currency remembered from earlier runs |
| `parsed` | `ParsedRequest` | Role, location, country code, seniority, work mode, currency |
| `clarity` | `ClarityCheck` | Latest verdict: `is_clear`, ambiguities, 1–3 questions, fallback assumptions |
| `clarify_rounds` | int | Pauses so far (max 2) |
| `qa_log` | list | Every question round and the answer |
| `assumptions` | list[str] | Assumptions the agent made itself |
| `search_plan` | `SearchPlan` | Titles, country, `where`, `max_days_old`, target count, currency |
| `messages` | `add_messages` | Model ⇄ `search_jobs` conversation for the current fetch round |
| `tool_calls_used` | int | Tool calls this round (max 6) |
| `postings_fetched` | int | Raw postings from Adzuna, before dedupe |
| `postings` | list[dict] | Deduped, relevant postings: the evidence |
| `fetch_retries` | int | Broaden-and-refetch rounds (max 2) |
| `batch_results` | `operator.add` | One result per parallel batch |
| `analysis` | dict | Merged numbers: demand, salary, skills, outlook signals |
| `brief` | `MarketBrief` | The final structured brief |
| `warnings` | `operator.add` | API errors, low data, caps hit: shown in `run_notes` |

</details>

---

## 📄 What you get

<img src="docs/media/brief.jpg" width="820" alt="A real brief for Data Analyst, Bangalore">

Every brief has the same structure (`scout/models.py`):

- **Summary**: 2–3 sentences on the market.
- **Insights**: each with a `confidence` tag (High / Medium / Low), `n_postings`, and `evidence_posting_ids` (real Adzuna ids).
- **Recommendations**: job title, salary band (p25–p75 of disclosed pay), top skills to lead the JD with.
- **Hiring outlook**: exactly one of *Favourable / Competitive / Hard to fill*, with a one-line reason.
- **Run notes**: questions asked, answers, postings fetched vs analysed, retries used, assumptions, warnings.

Two real runs against the live API are committed in [`samples/`](samples/):
[clear: Data Analyst, Bangalore](samples/clear_data_analyst_bangalore/brief.md) · [ambiguous: Engineer, Texas](samples/ambiguous_engineer_texas/brief.md)

---

## 🧩 Design decisions

<img src="docs/media/analysis.jpg" width="820" alt="Salary normalisation rules">

- **Numbers in code, words from the LLM.** `scout/analysis/` computes counts, shares, medians and percentiles. The LLM gets *facts* with the numbers already formatted, and `sentence_is_grounded` rejects any sentence that sneaks in a number of its own.
- **Salary normalisation.** Adzuna-predicted salaries (`salary_is_predicted == "1"`) are excluded. The period comes from the text ("per hour", "LPA"...) or the size of the number (a US salary of 25 is hourly), then gets converted to annual. Values that could be annual *or* monthly with no clue are left out and counted, not guessed. Impossible values and Tukey outliers are dropped. Below 5 disclosed salaries there is no band.
- **Skills.** The LLM lists skills per posting (25 per call, run in parallel). Code merges spellings (Postgres = PostgreSQL, JS = JavaScript, PowerBI = Power BI), drops broad fields ("AI", "analytics"), and counts each skill **once per posting**. If the LLM fails, keyword matching takes over.
- **Confidence** (`scout/constants.py`): High = 30+ postings, Medium = 10–29, Low = under 10. Pay drops to Medium when the middle-50% range is very wide.
- **Hiring outlook** is a rule over 4 signals computed in code: volume, freshness, number of employers, pay spread. 0–1 points → Favourable, 2 → Competitive, 3–4 → Hard to fill. The LLM only writes the reason.
- **Robust by default.** The tool retries 429 / 5xx / timeouts with backoff and returns a clean error the model can read. Every LLM call is `with_structured_output` + validation + `with_retry` + `with_fallbacks`, and every node has a non-LLM fallback, so even a full LLM outage still produces a brief (tested).
- **Bounded loops.** Clarify: max 2 rounds · broaden: max 2 retries · tool calls: max 6 per round · postings analysed: max 600.
- **Memory.** A SQLite-backed LangGraph `Store` remembers each user's country and currency between runs.

The full reasoning for each node, field and threshold is in [docs/EXPLAIN.md](docs/EXPLAIN.md), and the one-page write-up is in [WRITEUP.md](WRITEUP.md).

---

## ⚠️ Honest limitations

**Not solvable with this data source, so every brief states them:**
- **Skills are undercounted.** The Adzuna API returns description snippets, not full job descriptions, and scraping is out of scope. Skill shares are lower bounds.
- **Indian pay is often undisclosed.** For example, only 6 of 79 Bangalore postings stated pay, so that band is marked Low confidence.
- **Outlook is demand-side only.** There's no candidate-supply data, so "Hard to fill" means heavy employer competition, not a measured shortage.

**Mitigated in code:** unclear pay periods are excluded rather than guessed · title abbreviations (SDE, SWE, BI, PM) are expanded · `--persist` keeps paused runs across restarts. Unusual job titles can still be missed by the title filter.

**Next:** more job sources (full descriptions and pay), embedding-based relevance, and an evaluation set of hand-labelled briefs.

---

## 🗂️ Project layout

```
scout/
  __main__.py      CLI (streams each step, pauses for questions, resumes the same thread)
  graph.py         StateGraph wiring, checkpointers, Store, Mermaid export
  state.py         ScoutState: typed, commented field by field
  models.py        Pydantic models for every LLM output and the MarketBrief
  constants.py     every threshold, with the reason for its value
  prompts.py       all prompt text in one place
  llm.py           init_chat_model + structured output + retry/fallback
  tools/adzuna.py  search_jobs @tool
  nodes/           understand · search · analyse · brief
  analysis/        salary · skills · demand · outlook (pure Python)
  render.py        Markdown rendered from the MarketBrief JSON
app.py             Streamlit UI
tests/             43 tests: respx-mocked Adzuna, fake LLM, interrupt/resume, batching, retry caps
samples/           two live runs
docs/              graph.md · EXPLAIN.md · media/
```

<div align="center"><sub>Built by <a href="https://github.com/GamerxD01">Chandra Prakash</a> for the Joveo AI Enablement Engineer Fellowship take-home.</sub></div>

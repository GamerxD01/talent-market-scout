# EXPLAIN: a plain walkthrough of the whole agent

This is your study guide. If you can explain everything here in your own words, you can explain the project.

## 1. One run, start to finish

Take "Engineer, Texas":

1. **`intake`** strips extra spaces, resets the counters, and looks up the user's saved preferences in the Store (for example `{"country": "us"}` from an earlier run).
2. **`assess_clarity`** calls the LLM with the `ClarityCheck` schema. The model says `is_clear=False`, gives the ambiguities ("which engineer", "which part of Texas") and 2 questions, and fills `fallback_assumptions`.
3. **`route_clarity`** (decision 1) sees `is_clear=False` with 0 rounds used and returns `"unclear"`, so the run goes to `clarify`.
4. **`clarify`** calls `interrupt({...questions...})`. The run **stops here**. `MemorySaver` saves the whole state under `thread_id`, and the CLI prints the questions.
5. You answer. The CLI calls `graph.stream(Command(resume="Software | Austin"), same config)`. LangGraph reloads the saved state and **re-runs `clarify` from the start**; this time `interrupt()` returns your answer instead of pausing. The node adds the answer to `qa_log` and sets `clarify_rounds = 1`.
6. The edge goes back to **`assess_clarity`**, which now sees your answer and returns `is_clear=True`, role "Software Engineer", location "Austin, Texas", country "us".
7. **`plan_search`** gets a `SearchPlan` from the LLM: titles ["Software Engineer", "Software Developer"], `where="Austin, Texas"`, last 30 days. `_fix_plan` then forces a supported country and sets the currency from the country (Adzuna reports pay in local currency).
8. **`approve_plan`** does nothing with `--auto-approve`. Otherwise it is a second `interrupt()` where you can edit the plan.
9. **`fetch_agent`** sends the plan to the model, which has `search_jobs` bound. The model replies with tool calls, e.g. `search_jobs("Software Engineer", country="us", where="Austin, Texas", pages=2)`.
10. **`route_after_fetch_agent`** sees tool calls and goes to **`tools`** (`ToolNode`). That runs the real HTTP calls and returns `ToolMessage`s: a short text for the model, plus the postings in `.artifact`. The edge goes back to `fetch_agent`, and the model sees "Fetched 100 postings..." and either searches more or stops. The loop is capped at 6 tool calls per round.
11. **`dedupe_filter`** collects the artifacts, removes duplicates (same Adzuna id, or same normalised title+company+location), and filters by title: an exact title match is kept, a partial match goes to the LLM for a relevance check, and no match is dropped.
12. **`route_enough_postings`** (decision 2): 30 or more postings → `"enough"`. Fewer → `"too_few"` → **`broaden`**, which adds titles, widens the location (Austin → Texas → whole country) and allows older postings, clears the message history, and loops back to `fetch_agent`. After 2 broadens it continues anyway.
13. **`prepare_batches`** sorts by date and caps at 600. **`fan_out_batches`** returns one `Send("analyse_batch", batch)` per 200 postings, and **LangGraph runs them in parallel**.
14. **`analyse_batch`** extracts skills with the LLM (25 postings per call) and computes the annual salary and age of each posting. It returns per-posting records, not averages.
15. **`merge_results`** waits for all batches (the `operator.add` reducer collects them), then computes the final numbers. Medians must be computed on all the data, which is why batches return raw records.
16. **`write_brief`** builds *facts* in code, asks the LLM for sentences, rejects any sentence with an invented number, and assembles the `MarketBrief`. It also saves the user's country/currency to the Store.
17. The CLI saves `brief.json`, `brief.md` (rendered from the JSON) and `questions.json`.

## 2. Every node

| Node | Job | LLM? | Fallback if LLM fails |
|---|---|---|---|
| `intake` | Clean input, reset counters, load preferences | no | n/a |
| `assess_clarity` | Clear or not, parse fields, questions | `ClarityCheck` | Naive "role, location" split; treated as clear |
| `clarify` | `interrupt()` with questions; store the answer | no | n/a |
| `plan_search` | Titles, country, where, recency, target | `SearchPlan` | Use the parsed role and location directly |
| `approve_plan` | Optional `interrupt()` to approve or edit the plan | no | Invalid edits are ignored with a warning |
| `fetch_agent` | Model decides `search_jobs` calls | `bind_tools` | Run one call per planned title directly |
| `tools` | `ToolNode` executes the calls | no | The tool itself never raises |
| `dedupe_filter` | Collect, dedupe, relevance filter | `RelevanceBatch` for borderline titles only | Drop borderline titles |
| `broaden` | Wider titles, location, recency; reset messages | `BroadenSuggestion` | Whole country + older postings |
| `prepare_batches` | Sort by date, cap at 600 | no | n/a |
| `analyse_batch` | Skills, salary record, age per posting | `SkillExtraction` | Keyword matching |
| `merge_results` | All statistics + outlook signals | no | n/a |
| `write_brief` | Facts → sentences → `MarketBrief` | `BriefDraft` | Template sentences |

## 3. Every state field (why it exists)

- `raw_request`: needed by every prompt, and shown in the brief.
- `user_id`: the Store is keyed by user, so preferences don't leak between users.
- `auto_approve`: lets the clear sample (and the interviewer's live run) go straight through.
- `preferences`: loaded once in `intake` so nodes don't each call the Store.
- `parsed`: the structured version of the request. It's what the planner uses.
- `clarity`: the router needs `is_clear`; `clarify` needs `questions`.
- `clarify_rounds`: makes the loop bounded. Without it, a vague user could loop forever.
- `qa_log`: the LLM sees earlier answers, and it feeds the `run_notes`.
- `assumptions`: honesty. Whatever we decided without the user goes in the brief.
- `search_plan`: the single source of truth for what to search. `broaden` edits it.
- `messages`: the `add_messages` reducer is what makes the tool loop work (`ToolNode` appends `ToolMessage`s). It's reset per fetch round with `RemoveMessage(REMOVE_ALL_MESSAGES)` so a new round starts clean.
- `tool_calls_used`: caps tool calls per round, protecting the API quota and cost.
- `postings_fetched`: "fetched vs analysed" in the run notes shows how much was filtered out.
- `postings`: the evidence. Everything in the brief traces back to these ids.
- `fetch_retries`: bounds the broaden loop (max 2) and is reported in the brief.
- `batch_results`: an `operator.add` reducer, because several parallel `analyse_batch` nodes write to it in the same step. Without a reducer that would be a conflict error.
- `analysis`: all the computed numbers in one place, for the brief writer.
- `brief`: the output.
- `warnings`: also `operator.add`, so any node can append a warning without overwriting the others'.

## 4. Key design choices (and the one-line reason)

- **Decisions on conditional edges, not inside nodes**: visible in the graph diagram, testable on their own.
- **Caps inside the routers**: the bound is part of the decision you can see.
- **`content_and_artifact` tool**: the model reads 1 line per call, while the postings go in the artifact, which keeps tokens and cost down.
- **Never raise from the tool**: a 429 shouldn't kill a 2-minute run. The model gets an error message it can react to, and we log it.
- **Numbers in code**: an LLM can't be trusted to compute medians, and the brief must trace to postings.
- **Grounding check**: even prose can sneak in a wrong number, so we verify.
- **Batches return raw records**: you can't average medians, so the merge computes on all the data.
- **Currency follows the country**: Adzuna reports local currency, and converting would add an exchange-rate assumption.
- **`init_chat_model`**: provider and model are a setting, so the interviewer can run it with any key.
- **`with_retry` + `with_fallbacks` + validation**: malformed JSON or a provider error gets retried, then sent to the second model.
- **Store keyed by user**: "remember my currency" works across runs (SQLite file).

## 5. Thresholds (all in `constants.py`)

| Constant | Value | Why |
|---|---|---|
| `MAX_CLARIFY_ROUNDS` | 2 | One follow-up for a vague answer; more becomes annoying |
| `MAX_BROADEN_RETRIES` | 2 | City → state → country covers most cases |
| `ENOUGH_POSTINGS` | 30 | The same as the High-confidence threshold |
| `MAX_TOOL_CALLS_PER_ROUND` | 6 | Protects the free Adzuna quota |
| `ANALYSIS_BATCH_SIZE` | 200 | The brief: more than 200 → batch |
| `SKILL_EXTRACT_CHUNK` | 25 | Small enough for a cheap model to answer reliably |
| High / Medium / Low | 30+ / 10–29 / <10 | A median from 30+ points is stable; under 10 is anecdotal |
| `MIN_SALARIES_FOR_BAND` | 5 | A p25–p75 range from fewer points is noise |
| `SALARY_WIDE_SPREAD` | 0.8 | Middle-50% range wider than 80% of the median = no "typical" pay |
| Outlook | score 0–1 / 2 / 3–4 | Favourable / Competitive / Hard to fill (4 demand signals) |

## 6. 15 likely interview questions

1. **Why LangGraph and not a simple chain?** The flow has loops (clarify, broaden, tool calls), a pause and resume, and parallel batches. Those need state, conditional edges and a checkpointer, and a linear chain gives you none of them.
2. **How does interrupt/resume actually work?** `interrupt()` raises inside the node. LangGraph saves the state to the checkpointer under the `thread_id` and returns the interrupt payload. `Command(resume=x)` with the same `thread_id` reloads the state and re-runs that node from the top; this time `interrupt()` returns `x`. So any code before `interrupt()` must be safe to run twice, and mine has no side effects there.
3. **What happens if the user's answer is still vague?** `assess_clarity` runs again. It may ask once more (round 2). After 2 rounds it stops asking, uses the model's `fallback_assumptions`, and logs them in `run_notes.assumptions`.
4. **Why is the cap in the router and not the node?** The decision and its bound are in one place you can read and unit-test. The node only does its job.
5. **How does the model "decide" the tool calls?** `bind_tools([search_jobs])` sends the tool schema to the model. It returns `tool_calls` with its own arguments (title, location, pages). `ToolNode` executes them, and the results go back as `ToolMessage`s so it can decide again.
6. **What stops an infinite tool loop?** `tool_calls_used` is capped at 6 per round. If the model asks for more, they're trimmed, and once the cap is reached `fetch_agent` stops calling the model.
7. **What if Adzuna rate-limits you?** 429, 5xx and timeouts are retried with exponential backoff (respecting `Retry-After`), 3 attempts in total. Then the tool returns `ERROR ...` as text; the model can adapt, and the error goes into `run_notes.warnings`. 401/400 aren't retried.
8. **How do you make sure numbers aren't hallucinated?** All numbers are computed in `analysis/`. The LLM gets facts with pre-formatted numbers, and `sentence_is_grounded` rejects any sentence containing a number that isn't in its fact.
9. **How do you handle hourly vs annual salaries?** Predicted salaries are excluded. Then: midpoint of min/max → period from the text (per hour, LPA, monthly) → otherwise from magnitude per currency → annualise (×2080, ×260, ×12) → drop impossible values → Tukey outliers → median and p25–p75.
10. **Why count a skill once per posting?** We want "what share of employers ask for X". A posting that says "SQL" five times is still one employer.
11. **Why `Send` and what does the reducer do?** `Send` starts one `analyse_batch` per batch in parallel within the same step. Since they all write `batch_results` at once, the `operator.add` reducer concatenates their lists instead of raising a conflict.
12. **Why don't batches return medians?** A median of medians isn't the median. Batches return per-posting records, and `merge_results` computes on everything.
13. **How did you choose the confidence thresholds?** A sample of 30+ gives a stable median and shares. 10–29 shows the direction but not exact values. Under 10 is anecdotal. Pay is capped at Medium if the spread is very wide. All of this is in `constants.py`.
14. **What's the weakest part?** The data: Adzuna snippets undercount skills, and many Indian postings hide pay. I can't fix either without another data source, so every brief states them. Things I could fix, I did: salaries that could be annual or monthly are excluded instead of guessed, title abbreviations are expanded, and `--persist` keeps paused runs across restarts. With more time: more sources, embedding relevance, and an eval set.
15. **How would you productionise it?** A Postgres checkpointer (the CLI already has a SQLite one behind `--persist`), a shared Store, async fetches, caching per (role, location, day), tracing (LangSmith), an eval suite on hand-labelled briefs, and per-client rate limits.

**Bonus: "Walk me through what happens with Data Analyst, Bangalore."** Clear → no pause → plan (3 titles, Bangalore, 30 days) → the model makes about 3 calls → dedupe/filter → 30+ postings → 1 batch → skills, pay and demand → brief with High-confidence volume, pay with confidence based on how many disclose pay, and an outlook from the 4 signals.

# Write-up: Talent Market Scout Agent

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`ScoutState`, 19 commented fields). It runs in four stages:

1. **Understand.** `intake` cleans the request and loads remembered preferences from a LangGraph Store. `assess_clarity` returns a Pydantic `ClarityCheck`.
2. **Search.** `plan_search` returns a `SearchPlan`. An optional `approve_plan` pause comes next. Then `fetch_agent` (the model with `bind_tools([search_jobs])`) loops with a `ToolNode`, and `dedupe_filter` collects the results.
3. **Analyse.** `Send` fans the postings out to parallel `analyse_batch` workers (one per 200 postings). Their results join through an `operator.add` reducer in `merge_results`.
4. **Write.** `write_brief` produces a `MarketBrief`, saved as JSON with the Markdown rendered from it in code.

The two decisions the brief asks for are **conditional edges**: `route_clarity` (clear → skip, unclear → clarify) and `route_enough_postings` (enough → analyse, too few → broaden and re-fetch). Each cap lives in the router, so the bound shows in the graph. Keeping decisions on edges rather than inside nodes makes the control flow visible in the diagram, unit-testable on their own (they're pure functions of state), and keeps every node to one job.

The core design rule is **numbers in code, words from the LLM**. The LLM parses, plans, picks searches, extracts skills from snippets and writes sentences. Every count, share, median and percentile is computed in Python, and each insight carries `n_postings` and `evidence_posting_ids`. A grounding check throws away any LLM sentence that contains a number not present in its fact.

## Human-in-the-loop

- **Clarify.** The `clarify` node calls `interrupt({"questions": [...]})` when the request is ambiguous ("Engineer" with no discipline, "Texas" with no city). `MemorySaver` saves the state under the `thread_id`. The CLI or UI shows the questions, and `Command(resume=answers)` re-enters the same node on the same thread. The answers go into `qa_log`, and the graph loops back to `assess_clarity` to check again.
- **Bounded.** A vague answer ("idk, any") gets at most one more round. After 2 rounds the agent proceeds on the model's stated fallback assumptions and logs them in `run_notes.assumptions`.
- **Clear requests never pause.** "Data Analyst, Bangalore" goes straight through.
- **Plan approval.** The second interrupt, `approve_plan`, lets the user edit titles, location or recency before any API call. `--auto-approve` skips it.

## Failure modes (honest)

- **Truncated descriptions.** Adzuna gives description snippets only, so skills are undercounted, and the share for each skill is a lower bound.
- **Pay disclosure.** Many Indian postings don't disclose pay. Adzuna's predicted salaries are excluded on purpose, so bands can rest on few data points. Below 5 disclosed salaries there is no band, and confidence drops.
- **Pay-period heuristics.** Hourly/monthly vs annual is detected from text, then from magnitude. Values that could honestly be either annual or monthly, with no text clue, are excluded and counted rather than guessed. Tukey outlier removal catches most remaining mistakes, but not all.
- **LLM skill-extraction noise.** The model can return duties as skills or miss some. The canonical map and the once-per-posting count limit the noise, and a keyword fallback covers failures.
- **Relevance filter misses.** It's title-based (cheap), with an LLM check only for borderline titles, capped at 80. Unusual titles for the right job can be dropped, and generic titles can slip through.
- **Outlook is demand-side only.** There's no candidate-supply data, so "Hard to fill" means heavy employer competition, not a measured shortage.
- **Paused runs.** `MemorySaver` (the default) loses them if the process exits; `--persist` uses a SQLite checkpointer that survives restarts.

Everything else degrades instead of crashing: API 429/5xx/timeouts are retried and then reported, LLM failures fall back to a second model and then to deterministic code, and zero results produce an honest Low-confidence brief.

## What's next

1. More job sources (LinkedIn/Naukri feeds via licensed APIs, company career pages) to fix truncation and India pay coverage.
2. Better relevance: embedding similarity between posting and role, instead of title tokens.
3. An evaluation set of hand-labelled briefs and postings to measure skill-extraction precision/recall and salary-band error.
4. A Postgres checkpointer and Store for multi-user hosting, plus a deployed UI.

# Agent graph

Generated with `build_graph().get_graph().draw_mermaid()` (`python -m scout.graph`).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_clarity(assess_clarity)
	clarify(clarify)
	plan_search(plan_search)
	approve_plan(approve_plan)
	fetch_agent(fetch_agent)
	tools(tools<hr/><small><em>__tools = search_jobs</em></small>)
	dedupe_filter(dedupe_filter)
	broaden(broaden)
	prepare_batches(prepare_batches)
	analyse_batch(analyse_batch)
	merge_results(merge_results)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	analyse_batch --> merge_results;
	approve_plan --> fetch_agent;
	assess_clarity -. &nbsp;unclear&nbsp; .-> clarify;
	assess_clarity -. &nbsp;clear&nbsp; .-> plan_search;
	broaden --> fetch_agent;
	clarify --> assess_clarity;
	dedupe_filter -. &nbsp;too_few&nbsp; .-> broaden;
	dedupe_filter -. &nbsp;enough&nbsp; .-> prepare_batches;
	fetch_agent -.-> dedupe_filter;
	fetch_agent -.-> tools;
	intake --> assess_clarity;
	merge_results --> write_brief;
	plan_search --> approve_plan;
	prepare_batches -.-> analyse_batch;
	prepare_batches -.-> merge_results;
	tools --> fetch_agent;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

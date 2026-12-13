# Samples

Real runs against the live Adzuna API. Each folder has `brief.json`, `brief.md`
and `questions.json` (questions asked + answers given).

| Folder | Command | What it shows |
|---|---|---|
| `clear_data_analyst_bangalore/` | `python -m scout "Data Analyst, Bangalore" --auto-approve --out samples/clear_data_analyst_bangalore` | Clear request, no pause |
| `ambiguous_engineer_texas/` | `python -m scout "Engineer, Texas" --auto-approve --out samples/ambiguous_engineer_texas` | Clarifying pause, answers, resume on the same thread |

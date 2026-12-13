# Sample runs

Each folder holds one complete run:

| File | Contents |
|---|---|
| `brief.json` | The structured brief, straight from the Pydantic model |
| `brief.md` | The same brief rendered as readable Markdown |
| `run.json` | Questions asked, answers given, the full run log, and every jobs-API call with its arguments, result count and latency |

## The runs

### `01_clear_data_analyst_bangalore` — clear request, no pause

`Data Analyst, Bangalore` is unambiguous, so `assess_ambiguity` routes straight
to `plan_search` and the run completes without stopping. `run.json` shows
`questions_asked: []`.

### `02_ambiguous_engineer_texas` — ambiguous request, pause and resume

`Engineer, Texas` trips both ambiguity rules: the role names no discipline, and
Texas could mean the state or one city. The graph pauses at
`clarify_with_user`, asks two questions, and resumes on the same thread with the
answers folded into state — you can see the role change from `Engineer` to
`Software Engineer` and the location from `Texas` to `Austin` in the run log.

### `03_niche_role_broadens` — thin market, retry loop

An extra run, not required by the brief, included because it exercises the
second routing decision. The first fetch returns too few postings, so the graph
broadens twice (wider date window, then dropped seniority qualifiers), and then
continues with what it has rather than looping forever. The brief says so in its
run notes and tags the findings `Low` confidence.

## Reproducing

```bash
python scripts/make_samples.py
```

`GENERATED_WITH.txt` records which model and jobs provider produced the files
currently in this folder.

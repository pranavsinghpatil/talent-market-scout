# Talent Market Scout

**Live app: <https://scout-flow.streamlit.app/>**

A human-in-the-loop LangGraph agent that turns a hiring request into an
evidence-backed talent market brief: how many roles are open, what they pay,
which skills employers ask for, and how hard the role will be to fill.

Try `Engineer, Texas` in the live app to watch it stop and ask before it
searches anything. The **How it ran** tab draws the agent's flow against the
assessment's own reference chart, with the path that run took marked on it:

[![The How it ran tab, showing the agent's flow with the path this run took marked on it](docs/demo-poster.png)](docs/demo.mp4)

*A walkthrough is in [`docs/demo.mp4`](docs/demo.mp4) — an ambiguous request,
the pause, the brief, and the scoring code behind it.*

---

## It knows what it doesn't know

Ask it about Data Analysts in Bangalore. It finds 72 relevant postings from 59
distinct employers, computes a median advertised salary of INR 15.5L — and then
refuses to recommend a band:

| Confidence | Postings | Finding |
|---|---:|---|
| High | 72 | There are 72 relevant postings live with a median age of 11 days. |
| Low | 6 | Median advertised pay is INR 1,550,000 per year (middle 50%: INR 1,462,500 to INR 1,825,000), from the 6 of 72 postings that disclose pay (8%). |

> **Salary band:** not recommended — see notes
>
> *No salary band is recommended: only 6 of 72 relevant postings disclosed pay,
> which is too thin to quote.*

It has the median. It could print it as a headline and look authoritative. A
brief that quotes a confident band off six postings is worse than one that says
the data isn't there — so the figure is shown, tagged `Low`, carrying its own
denominator, and kept out of the recommendation.

Everything below exists to make that behaviour possible.

![The brief in the app: four findings, each tagged with its confidence and the postings behind it, and a recommendation section declining to quote a salary band](docs/screen-brief.png)

*Every finding carries its own confidence tag and the count behind it. The
recommendation declines the band rather than quoting one off two postings.*

[Read the full brief](samples/01_clear_data_analyst_bangalore/brief.md) ·
[the one that pauses to ask](samples/02_ambiguous_engineer_texas/brief.md) ·
[the one that broadens twice](samples/03_niche_role_broadens/brief.md)

---

## Run it

```bash
./scripts/setup.sh     # .venv, dependencies, a working .env
make ui                # Streamlit at localhost:8501
```

Python 3.10+. **No API keys required.** The setup script writes offline
defaults, so a fresh clone runs and the whole test suite passes with a
deterministic stub standing in for the model and a fixture provider for the
jobs API. Add real keys to `.env` for live data.

```bash
make clear         # a request that needs no clarification
make ambiguous     # one that stops and asks two questions
make niche         # one that broadens its search twice
make test          # 86 tests, no network
```

Setup detail, configuration, rate limits and trade-offs:
[`docs/setup.md`](docs/setup.md). Design reasoning:
[`docs/writeup.md`](docs/writeup.md).

---

## The one design decision that matters

**The LLM reads; Python counts.**

Every batch of postings goes to the model with one job: extract facts from each
posting — is it relevant, which skills does it name, does it state a salary and
over what period. The model is explicitly told not to count, average or
summarise.

Then [`app/scoring.py`](app/scoring.py) — plain Python, unit-tested — computes
every number in the brief: posting counts, the salary median and interquartile
range, per-posting skill frequencies, employer concentration, the confidence
tag on each insight, and the hiring outlook verdict.

The model gets one more turn at the end, to *phrase* those facts. It is handed
the computed figures and told every number it writes must already appear in
them. Confidence tags and support counts are then re-attached from scoring by
id, overriding whatever the model wrote, and a guard checks that no figure
changed in the rewording.

This is why every figure traces back to specific postings, why the same
postings always produce the same numbers, and why the agent can say
"Low confidence, 6 postings" instead of quietly bluffing.

---

## The graph

```mermaid
graph TD
    START([start]) --> intake_request
    intake_request --> assess_ambiguity
    assess_ambiguity -. ambiguous .-> clarify_with_user
    assess_ambiguity -. clear .-> plan_search
    clarify_with_user --> plan_search
    plan_search -. approval on .-> approve_plan
    plan_search -. approval off .-> gather_postings
    approve_plan --> gather_postings
    gather_postings -. too few, retries left .-> broaden_search
    broaden_search --> gather_postings
    gather_postings -. enough, or budget spent .-> analyse_batch
    gather_postings -. no postings .-> merge_findings
    analyse_batch --> merge_findings
    merge_findings --> write_brief
    write_brief --> render_markdown
    render_markdown --> END([end])

    clarify_with_user:::pause
    approve_plan:::pause
    classDef pause fill:#ffe9b3,stroke:#d79a00
```

Regenerate from the compiled graph with
`python -c "from app.graph import graph_mermaid; print(graph_mermaid())"`.

### State

[`app/state.py`](app/state.py) defines `ScoutState` as a `TypedDict`, grouped by
the phase that writes each field. Three fields use reducers instead of
last-write-wins:

| Field | Reducer | Why |
|---|---|---|
| `postings` | `merge_postings` | The fetch node runs up to three times. Each run must *add* to what we have, and the reducer de-duplicates on merge — so "state.postings contains no duplicates" holds no matter who writes to it. |
| `batch_findings` | `operator.add` | The Send API fans out N parallel analysis nodes that all write this one key. The reducer *is* the fan-in. |
| `run_log`, `assumptions`, `errors` | `operator.add` | The audit trail has to survive every node and land in the brief's run notes. |

De-duplication keys on title + company + location rather than the API's id,
because aggregators list the same vacancy under several ids.

### The two routing decisions

![The How it ran tab showing both routing decisions with the branch each took, and the three jobs-API calls the model chose with the number of postings each returned](docs/screen-routing.png)

*The **How it ran** tab reports both decisions with the branch taken and why,
then lists the API calls the model chose for itself — the agent explaining its
own route rather than me asserting it took one.*

Both are conditional edges that read a value a node already put in state. The
edge functions make no model calls and do no I/O, so routing is deterministic
and legible in a trace.

1. **`needs_clarification`** — pause only when `assess_ambiguity` said the
   request is ambiguous *and* produced questions. An empty question form is
   worse than no pause.
2. **`enough_postings`** — fewer than `MIN_POSTINGS` and retries left, go to
   `broaden_search`; otherwise return the `Send` fan-out directly. One edge
   expresses both "retry" and "fan out into N parallel nodes", with no extra hop.

### The human-in-the-loop pause

![The app paused mid-run, asking which engineering discipline is meant, with a free-text option and a note that a blank answer means the agent assumes the broadest reading](docs/screen-pause.png)

*`Engineer, hyderabad` is too vague to search, so the run stops here. The stage
rail shows how far it got; a blank answer is allowed and becomes a recorded
assumption rather than a second round of questions.*

```python
answers = interrupt({"type": "clarifying_questions", "questions": [...]})
# ... resumed here by graph.invoke(Command(resume=answers), config)
```

LangGraph checkpoints the state, raises out of the run, and returns the payload
as `result["__interrupt__"]`. Resuming the **same `thread_id`** with
`Command(resume=...)` re-executes this node from the top, and this time
`interrupt()` returns the answers instead of raising.

That re-entrancy is the thing to design around: nothing expensive or
non-idempotent may happen *before* the `interrupt()` call, because it runs twice.
In `clarify_with_user` everything above the call is pure reads.

The checkpointer is what makes this work, and which one you pick matters more
than it looks. `MemorySaver` keeps a paused run in process memory, so a restart
between the question and the answer loses it — and resuming a thread the
checkpointer no longer has **does not fail loudly**: it quietly starts a fresh
run with an empty request, which pauses again asking about nothing. On a hosted
deployment that restart happens every time the app sleeps.

So `CHECKPOINT_DB` selects SQLite and the deployed app sets it, which makes a
pause survive a restart; `PostgresSaver` is the same swap again for a real
multi-instance service. The interface also calls `thread_exists` before
resuming and says the run expired rather than looping the visitor.
Both behaviours are pinned in [`tests/test_graph.py`](tests/test_graph.py).

The checkpointer is wired with an explicit [msgpack allowlist](app/graph.py) of
our own Pydantic models rather than LangGraph's permissive default, so the saver
round-trips what we put in it and nothing else.

---

---

## What the agent does, step by step

| Step | Node | What it does |
|---|---|---|
| 1 | `intake_request` | Free text → typed `HiringRequest`. Applies remembered preferences. |
| 2 | `assess_ambiguity` | LLM verdict **plus** deterministic rules. Rules win ties — a false pause costs ten seconds, a wrong brief costs a client conversation. |
| 2 | `clarify_with_user` | `interrupt()`, 1–3 questions, resume, merge answers. |
| 3 | `plan_search` | 2–5 title variants, location, date window, target volume. |
| 3 | `gather_postings` | Binds `search_job_postings` to the model and lets it choose the calls. Has a deterministic fallback if the model makes none. |
| 3 | `broaden_search` | Staged widening: attempt 1 widens the date window, attempt 2 also drops seniority qualifiers. Max 2. |
| 4 | `analyse_batch` × N | Parallel via `Send`. Each sees ~40 postings, so context use is a function of `BATCH_SIZE`, not market size. |
| 4 | `merge_findings` | Deterministic merge: counts, medians, variant merging, concentration. |
| 5 | `write_brief` | Facts from scoring, wording from the LLM, confidence tags re-attached from scoring. |
| 5 | `render_markdown` | Pure function of the brief, so JSON and Markdown can never disagree. |

### Confidence tags

![Evidence tables showing demand and pay side by side, with a bar chart of the most requested skills and each skill's share](docs/screen-evidence.png)

*The evidence behind the tags, including the denominators: 42 of 48 postings
analysed, pay disclosed in 2 of 42, and skill shares measured only over the
postings that named a skill.*

Set by [`volume_confidence`](app/scoring.py) and
[`salary_confidence`](app/scoring.py), with thresholds in
[`app/config.py`](app/config.py):

| Tag | Count-based insights | Pay insights |
|---|---|---|
| **High** | ≥ 25 postings **and** ≥ 50% of relevant postings | ≥ 20 postings disclose pay **and** ≥ 35% disclosure rate |
| **Medium** | ≥ 10 postings **and** ≥ 25% | ≥ 8 postings disclose pay |
| **Low** | anything less | anything less |

Both conditions are required, in both directions. 40 postings out of 1000 is a
minority pattern, not strong evidence; 3 out of 4 is a high share of almost
nothing. Pay is gated on *disclosure* rather than volume, because 300 postings
are worthless if four of them state a salary.

If fewer than 8 postings disclose pay, **no salary band is recommended at all**
and the brief says why. Quoting a band off three postings is the most damaging
thing this agent could do to a CSM's credibility.

### Hiring outlook

One verdict per brief, from a transparent score in
[`hiring_outlook`](app/scoring.py). +1 "hard" for each of: a thin market, one
employer holding over 35% of postings, a third of postings under a week old, pay
disclosed in under 20%. −1 for a deep market spread across employers.
score ≥ 2 → **Hard to fill**; score == 1 → **Competitive**; else **Favourable**.
The signals that fired are reported alongside the verdict.

---

---

## Edge cases

| Case | Handling |
|---|---|
| More than 200 postings | Sliced into `BATCH_SIZE` chunks, fanned out with `Send`, merged by the state reducer. Capped at `MAX_POSTINGS` as a cost guard. |
| Niche role, few postings | Broadens twice, then continues and tags findings `Low`, with the widening recorded in run notes. |
| Vague request | Deterministic ambiguity rules fire even if the model is agreeable. |
| Vague *answer* to a clarifying question | Detected against a list of empty answers. The agent assumes the broadest reading and records it as an assumption rather than asking again — a second round of questions annoys the user more than a disclosed assumption. |
| Hourly vs annual pay | Annualised (2080h / 240d / 48w / 12m) and recorded as an assumption. A figure with no period is inferred from magnitude, also disclosed. |
| Pay outside a plausible range | Treated as a parse error, excluded, and counted in run notes. |
| Mixed currencies | Reported in the dominant currency; others excluded rather than FX-converted, because an invented exchange rate makes a median untraceable. |
| No salary data at all | Brief states it plainly and recommends no band. |
| API rate limit / timeout / 5xx | Exponential backoff, 4 attempts. A failure returns a structured error to the model rather than raising, so it can try a different title. |
| LLM returns malformed output | Two attempts on the primary model, then a fallback model, then a graceful degrade per node. |
| A batch fails entirely | Skipped, not fatal. `merge_findings` reports exactly how many postings were lost. |
| Model hallucinates a posting id | Facts for unknown ids are discarded so phantom postings cannot inflate counts. |

---

## What running it taught me

Four of these were found by pointing the agent at live data, not by reading my
own code. Each one changed a number in the output.

**The analyser was rejecting the planner's own search terms.** The planner
proposed title variants, the jobs API returned postings for them, and the
analyser then judged relevance against the user's original title — so it threw
out 72 of 109 postings it had gone looking for on purpose. The fix was to pass
`title_variants` into the batch state as accepted equivalents. Rejection rate
went from 66% to 8%. The lesson that stuck: two nodes can each be correct
about their own job and still disagree, and the state is where that disagreement
hides.

**The outlook verdict was reading pay secrecy as scarcity.** Data Analyst in
Bangalore came back "Hard to fill" — with 59 employers hiring. The score was
adding +1 for low pay disclosure and +1 for fresh postings, which are
advertising behaviours, and weighting them equally with genuine scarcity
signals. Rebuilt as a ladder where employer breadth outranks churn. Austin
flipped from "Hard to fill" to "Competitive", which matches what the postings
actually show.

**Predicted salaries were being counted as disclosed salaries.** Adzuna returns
a `salary_is_predicted` flag on estimates it generates itself. I was reading
the figure and ignoring the flag, so the agent reported employer pay
transparency that did not exist — Austin's disclosure rate dropped from 60% to
15% once 34 estimates were excluded. The lower number is the true one, and it
is the kind of error that would never surface in a demo.

**Generated prose was being bound to computed facts by position.** The brief's
confidence tags were zipped onto the model's sentences in order. When scoring
merged two findings into one, every tag after it shifted by one row, producing a
"Low confidence, 0 postings" tag on a real salary figure. Now each fact carries
an id, the model's sentences are matched back by id, and a regex check confirms
no figure was invented or dropped in the rewording.

**And one found by deploying:** resuming a thread the checkpointer has lost
does not raise. LangGraph quietly starts a fresh run with an empty request,
which reaches the ambiguity check, finds nothing to search, and pauses again
asking about nothing. The visitor loops with no error anywhere. That is what
`thread_exists` and the SQLite checkpointer are for, and it is written up in
[`docs/writeup.md`](docs/writeup.md).

---

## Requirements checklist

**Minimum bar**

- [x] LangGraph `StateGraph` with a typed state schema — [`app/state.py`](app/state.py)
- [x] `interrupt()` + `Command(resume=...)` — [`app/nodes/clarify.py`](app/nodes/clarify.py)
- [x] Checkpointer — [`app/graph.py`](app/graph.py); `MemorySaver` by default, SQLite when `CHECKPOINT_DB` is set so a deployed pause survives a restart
- [x] Conditional edges for both routing decisions — [`app/graph.py`](app/graph.py)
- [x] Jobs API as a LangChain `@tool` bound to the model — [`app/tools/jobs_api.py`](app/tools/jobs_api.py)
- [x] Structured output through Pydantic — [`app/schemas.py`](app/schemas.py)

**Recommended**

- [x] Web UI that handles the pause — [`ui/streamlit_app.py`](ui/streamlit_app.py)
- [x] Deployed link — <https://scout-flow.streamlit.app/>; the app also accepts a visitor's own API keys when the shared quota runs out ([how](docs/setup.md#rate-limits))
- [x] Second pause: user approves or edits the search plan (`ENABLE_PLAN_APPROVAL=1`)
- [x] Parallel batch analysis with the `Send` API — [`app/nodes/analyse.py`](app/nodes/analyse.py)
- [x] Retries and a fallback model for malformed output — [`app/llm.py`](app/llm.py)

**Stretch**

- [x] Long-term memory via a LangGraph `Store` — [`app/memory.py`](app/memory.py). Remembers reporting currency *per country*, so a previous US run never quotes an Indian market in dollars.

---

---

## Known limitations

The honest version, in full, is in [`docs/writeup.md`](docs/writeup.md) and
[`docs/setup.md`](docs/setup.md). The short list:

- **Relevance is the weak link.** A single LLM judgement per posting decides
  `is_relevant`, and every figure downstream is a count over those judgements. A
  systematic misjudgement on an ambiguous title silently skews everything. There
  is no second opinion and no human review of exclusions.
- **Advertised pay is not market pay.** It is the midpoint of advertised bands
  from the minority of employers who publish them, which skews toward larger and
  more junior-heavy employers. The brief reports the disclosure rate so a reader
  can discount it, but it cannot correct the bias.
- **One jobs source.** Adzuna's coverage varies by country and city. A thin
  result may be a thin market or thin coverage, and the agent cannot tell which.
- **Descriptions arrive truncated**, so a skill named late in a long posting is
  invisible. Skills coverage is measured only over postings that named a skill,
  and the brief says so.
- **Skill merging is a dictionary.** Known variants collapse correctly; an
  unseen variant becomes its own entry and splits a count.
- **Annualisation assumes 2080 hours**, which is wrong for contract and shift
  roles.
- **Checkpoints are a local SQLite file.** A pause survives a restart but not a
  redeploy, and nothing is shared across instances.
- **One clarification round only.** If the answer is vague the agent assumes the
  broadest reading and discloses it rather than asking again.

---

## Tests

```bash
make test
```

86 tests, no network and no keys required. They cover skill-variant merging,
salary annualisation and the implausible-figure guard, predicted-pay exclusion,
the skill denominator, confidence thresholds in both directions, the outlook
ladder including the regressions that produced a wrong verdict, employer-name
merging, the de-duplication reducer, both routing functions, the jobs-API call
budget, per-run call accounting, credential isolation and key redaction, the
figure-preservation check on reworded findings, and full graph runs including
pause-and-resume, a vague answer, thread isolation, the retry budget, SQLite
checkpointing across a simulated restart, and a lost thread being detected
rather than silently restarted.

---

## Repo layout

```
app/
  config.py          all thresholds and settings, in one place
  schemas.py         Pydantic models: LLM inputs, analysis, the brief
  state.py           ScoutState + reducers
  graph.py           StateGraph wiring, conditional edges, checkpointer
  llm.py             provider-agnostic models + structured output with retries
  normalise.py       skill variants, salary annualisation, recency
  scoring.py         deterministic merge, confidence tiers, hiring outlook
  memory.py          cross-run preference Store
  render.py          brief → Markdown
  stub_llm.py        offline test double (not part of the agent)
  nodes/             one module per phase
  tools/             jobs API tool + mock provider
ui/streamlit_app.py  web UI that handles the pause
cli.py               command-line runner
scripts/             sample generation
tests/               86 tests
samples/             two required sample runs, plus a retry-loop run
docs/                write-up, setup notes, demo walkthrough
```

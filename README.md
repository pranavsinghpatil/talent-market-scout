# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an
evidence-backed talent market brief: how many jobs are open, what they pay,
which skills employers want, and how hard the role will be to hire.

```
"Engineer, Texas"
      ↓  pauses: which discipline? whole state or one city?
"software" / "Austin"
      ↓  plans titles → calls the jobs API → de-duplicates
      ↓  analyses in parallel batches → merges deterministically
Market brief: summary, insights with confidence tags, recommendations,
              hiring outlook, run notes
```

---

## The one design decision that matters

**The LLM reads; Python counts.**

Every batch of postings goes to the model with one job: extract facts from each
posting — is it relevant, which skills does it name, does it state a salary and
in what period. The model is explicitly told not to count, average or summarise.

Then [`app/scoring.py`](app/scoring.py) — plain Python, unit-tested — computes
every number in the brief: posting counts, the salary median and interquartile
range, per-posting skill frequencies, employer concentration, the confidence tag
on each insight, and the hiring outlook verdict.

The model gets one more turn at the end, to *phrase* those facts. It is handed
the computed figures and told that every number it writes must already appear in
them. The confidence tags and support counts are then re-attached from scoring,
overriding anything the model said.

This is why every figure in a brief traces back to specific postings, why the
same postings always produce the same numbers, and why the agent can say
"Low confidence, 4 postings" instead of quietly bluffing.

---

## Setup

```bash
git clone https://github.com/pranavsinghpatil/talent-market-scout.git
cd talent-market-scout
./scripts/setup.sh
```

That creates `.venv`, installs dependencies, writes a `.env` with offline
defaults, and runs the test suite to prove the install works. Or do it by hand:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### Run it with no API keys at all

The repo ships with an offline mode so you can see the whole graph work before
setting anything up. In `.env`:

```ini
LLM_MODEL=stub:offline
LLM_FALLBACK_MODEL=stub:offline
JOBS_PROVIDER=mock
```

```bash
python cli.py "Data Analyst, Bangalore"      # runs straight through
python cli.py "Engineer, Texas"              # pauses and asks you two questions
pytest -q                                     # 71 tests, no network needed
```

`stub:offline` is a regex-based [test double](app/stub_llm.py), not an LLM. It
exercises the plumbing — both interrupts, the retry loop, the parallel fan-out —
and is what the test suite runs against. `mock` is a
[deterministic jobs provider](app/tools/mock_provider.py) so sample runs are
reproducible and tests need no quota.

### Run it for real

1. **LLM.** Any provider. Put the model string and the matching key in `.env`:
   ```ini
   LLM_MODEL=google_genai:gemini-2.0-flash
   GOOGLE_API_KEY=...
   ```
   Switching to `anthropic:claude-sonnet-4-20250514` or `openai:gpt-4o-mini` is
   a one-line change — models are built through LangChain's `init_chat_model`,
   so no code knows which provider is in use.

2. **Jobs data.** Free Adzuna key from <https://developer.adzuna.com/>:
   ```ini
   JOBS_PROVIDER=adzuna
   ADZUNA_APP_ID=...
   ADZUNA_APP_KEY=...
   ```

```bash
python cli.py "Data Analyst, Bangalore"
streamlit run ui/streamlit_app.py    # web UI that handles the pause
```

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

The checkpointer is what makes this work. `MemorySaver` is enough here;
`SqliteSaver` or `PostgresSaver` would make a pause survive a restart. It is
wired with an explicit [msgpack allowlist](app/graph.py) of our own Pydantic
models rather than LangGraph's permissive default, so the saver round-trips what
we put in it and nothing else.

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

Set by [`volume_confidence`](app/scoring.py) and
[`salary_confidence`](app/scoring.py), with thresholds in
[`app/config.py`](app/config.py):

| Tag | Count-based insights | Pay insights |
|---|---|---|
| **High** | ≥ 25 postings **and** ≥ 50% of the relevant base | ≥ 20 postings disclose pay **and** ≥ 35% disclosure rate |
| **Medium** | ≥ 10 postings **and** ≥ 25% | ≥ 8 postings disclose pay |
| **Low** | anything less | anything less |

Both conditions are required, in both directions. 40 postings out of 1000 is a
minority pattern, not strong evidence; 3 out of 4 is a high share of almost
nothing. Pay is gated on *disclosure* rather than volume, because 300 postings
are worthless if four of them state a salary.

If fewer than 8 postings disclose pay, **no salary band is recommended at all**
and the brief says why. Quoting a band off three postings is the most damaging
thing this agent could do to a CSM's credibility.

### Three denominators, stated explicitly

A share is meaningless without the base it was computed over, and the three
bases here are genuinely different:

| Measure | Denominator | Why |
|---|---|---|
| Demand, employers, work mode | relevant postings | Every relevant posting has a title and an employer |
| **Skills** | relevant postings **with a full description** | Adzuna returns a truncated snippet for many adverts. A posting with no body text was never given room to name a skill, so counting it divides every skill by postings that could not have mentioned it. A live run reported SQL in 11% of Data Analyst adverts before this was fixed. |
| **Pay** | relevant postings, with API *estimates* excluded | Adzuna predicts a salary when the employer states none. Counting an estimate as disclosed inflates the rate and makes the median a model of a model. |

Where the skill denominator is zero — every advert came back as a snippet — the
brief says so as an insight rather than quietly omitting the skills section.

### Hiring outlook

One verdict per brief, from an explainable ladder in
[`hiring_outlook`](app/scoring.py):

1. Too few relevant postings to source from → **Hard to fill**
2. Half or more of the market posted in the last week, in a market that is not
   deep → roles are being reposted → **Hard to fill**
3. A deep market, or demand spread across 8+ distinct employers — literally
   "many employers chasing the same profile" → **Competitive**
4. Otherwise → **Favourable**

Pay disclosure and employer concentration are deliberately **not** scored.
They are reported next to the verdict as caveats, because neither measures
talent scarcity: non-disclosure is near-universal in some markets, and a single
dominant employer means *fewer* rivals, not more. An earlier version did score
them, and called Data Analyst in Bangalore "Hard to fill" — one of the deepest
analyst markets in India — purely because Indian adverts rarely publish salaries.
`tests/test_scoring.py` now pins that case.

The honest caveat: this pipeline measures **demand** (postings) and has no
candidate-side data at all, so "plenty of talent relative to demand" is inferred
from demand alone.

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
| LLM rate limit | Backed off with jitter on a budget of its own, so waiting one out never consumes a malformed-output retry. The `Send` fan-out issues several calls at once, so on a free tier the second and third can be refused purely for arriving together. |
| Jobs API returns a truncated description | Detected, reported in run notes, and excluded from the skill denominator rather than silently deflating every skill share. |
| Jobs API predicts a salary the employer never stated | Excluded from pay figures and counted in run notes. |
| Postings rejected as off-role | A sample is printed in the brief with the reason, so the judgement can be checked instead of trusted. |
| Model hallucinates a posting id | Facts for unknown ids are discarded so phantom postings cannot inflate counts. |

---

## Requirements checklist

**Minimum bar**

- [x] LangGraph `StateGraph` with a typed state schema — [`app/state.py`](app/state.py)
- [x] `interrupt()` + `Command(resume=...)` — [`app/nodes/clarify.py`](app/nodes/clarify.py)
- [x] Checkpointer (`MemorySaver`) — [`app/graph.py`](app/graph.py)
- [x] Conditional edges for both routing decisions — [`app/graph.py`](app/graph.py)
- [x] Jobs API as a LangChain `@tool` bound to the model — [`app/tools/jobs_api.py`](app/tools/jobs_api.py)
- [x] Structured output through Pydantic — [`app/schemas.py`](app/schemas.py)

**Recommended**

- [x] Web UI that handles the pause — [`ui/streamlit_app.py`](ui/streamlit_app.py).
      Streams the graph with `stream_mode="updates"` so each node reports as it
      finishes and the stage rail fills in — a run takes most of a minute, and a
      spinner tells the user nothing. Every finding shows its support as a
      visible share of the market analysed, and colour in the interface means
      confidence and nothing else.
- [ ] Deployed link — see [Deploying](#deploying)
- [x] Second pause: user approves or edits the search plan (`ENABLE_PLAN_APPROVAL=1`)
- [x] Parallel batch analysis with the `Send` API — [`app/nodes/analyse.py`](app/nodes/analyse.py)
- [x] Retries and a fallback model for malformed output — [`app/llm.py`](app/llm.py)

**Stretch**

- [x] Long-term memory via a LangGraph `Store` — [`app/memory.py`](app/memory.py). Remembers reporting currency *per country*, so a previous US run never quotes an Indian market in dollars.

---

## Configuration

Everything tunable is in `.env` and read once in [`app/config.py`](app/config.py).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `google_genai:gemini-2.0-flash` | `provider:model`, or `stub:offline` |
| `LLM_FALLBACK_MODEL` | `…-flash-lite` | Used when the primary returns malformed output twice |
| `JOBS_PROVIDER` | `mock` | `adzuna` or `mock` |
| `MIN_POSTINGS` | 25 | Below this, broaden and retry |
| `MAX_POSTINGS` | 400 | Hard cap before analysis |
| `BATCH_SIZE` | 40 | Postings per analysis batch |
| `MAX_BROADEN_RETRIES` | 2 | As the spec requires |
| `ENABLE_PLAN_APPROVAL` | 0 | Set to 1 for the second pause |

---

## Deploying

The Streamlit UI deploys free on Streamlit Community Cloud:

1. Push this repo to GitHub (public).
2. <https://share.streamlit.io> → **New app** → pick the repo → main file
   `ui/streamlit_app.py`.
3. **Advanced settings → Secrets**, paste your `.env` contents as TOML:
   ```toml
   LLM_MODEL = "google_genai:gemini-2.0-flash"
   GOOGLE_API_KEY = "..."
   JOBS_PROVIDER = "adzuna"
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   ```

Checkpoints live in process memory, so a cold start loses an in-flight pause.
For a real deployment, swap in `SqliteSaver` or `PostgresSaver`.

---

## Tests

```bash
pytest -q
```

71 tests, no network and no keys required. They cover skill-variant merging,
salary annualisation and the implausible-figure guard, confidence thresholds in
both directions, outlook scoring, the de-duplication reducer, both routing
functions, and five full graph runs including pause-and-resume, a vague answer,
thread isolation and the retry budget.

---

## Known limitations

Written out properly in [`docs/writeup.md`](docs/writeup.md). The short version:

- **Adzuna's search endpoint returns a truncated description, not the full
  advert** — typically a couple of hundred characters ending in an ellipsis.
  Skill extraction therefore reads a snippet for many postings. The agent
  detects truncation, excludes those postings from the skill denominator and
  reports the base it used, so the shares are honest — but it cannot recover the
  missing text, because the full advert is only on the employer's site and the
  assessment forbids scraping. Treat skill shares as floors, not estimates.
- **Relevance is the weak link.** A single LLM judgement per posting decides
  `is_relevant`, and everything downstream is a count over those judgements. A
  systematic misjudgement on an ambiguous title silently skews every figure. An
  earlier version rejected two thirds of a market because the analyser was judging
  postings against the literal requested title while the planner was deliberately
  searching adjacent titles; relevance is now judged against the plan's own title
  variants, and the brief prints a sample of exclusions with reasons. There is
  still no second opinion, and nobody reviews the exclusions it does not sample.
- **Advertised pay is not market pay.** It is the midpoint of advertised bands
  from the minority of employers who publish them, which skews toward larger and
  more junior-heavy employers. The brief reports the disclosure rate so the
  reader can discount it, but it cannot correct for the bias.
- **One jobs source.** Adzuna's coverage varies by country and city. A thin
  result may be a thin market or thin coverage, and the agent cannot tell which.
- **Skill merging is a dictionary.** Known variants collapse correctly; an
  unseen variant becomes its own entry and splits a count.
- **Annualisation assumes 2080 hours.** Wrong for contract and shift roles.
- **The checkpointer is in-memory**, so a restart loses an in-flight pause.
- **One clarification round only.** If the answer is vague the agent assumes and
  discloses rather than asking again.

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
tests/               71 tests
samples/             two required sample runs, plus a retry-loop run
docs/                write-up and demo notes
```

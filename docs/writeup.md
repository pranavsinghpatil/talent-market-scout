# Talent Market Scout Agent — write-up

*Pranav Singh Patil · [GitHub](https://github.com/pranavsinghpatil) · [Portfolio](https://pranavsingh.vercel.app)*

---

## Architecture

The agent is an explicit `StateGraph` of eleven nodes. State is a `TypedDict`
grouped by the phase that writes each field, which makes it readable as a
timeline: intake → clarification → plan → fetch → analysis → output, plus a
cross-cutting audit trail of run log, assumptions and errors that every node can
append to and that lands in the brief's run notes.

Three fields use reducers rather than last-write-wins, and each one exists to
hold an invariant that glue code would otherwise have to remember:

- **`postings`** merges with de-duplication. The fetch node can run three times
  (initial plus two broaden retries), so each run must add to what we have, not
  replace it. Putting the de-duplication in the reducer means "state.postings
  contains no duplicates" is true no matter how many places write to it. The key
  is title + company + location rather than the API's own id, because
  aggregators list the same vacancy under several ids.
- **`batch_findings`** appends. The `Send` fan-out spawns N parallel analysis
  nodes that all write this one key; the reducer *is* the fan-in, so there is no
  collection step to get wrong.
- **`run_log` / `assumptions` / `errors`** append, so the audit trail survives
  every node.

**The structural decision I would defend hardest: the LLM reads, Python counts.**
Each batch goes to the model with one job — extract per-posting facts (relevant
or not, which skills are named, whether a salary is stated and in what period).
The prompt explicitly forbids counting, averaging and summarising. Then
`app/scoring.py`, which is plain unit-tested Python, computes every number in
the brief: posting counts, salary median and interquartile range, per-posting
skill frequencies, employer concentration, the confidence tag on each insight,
and the outlook verdict. The model gets one final turn to *phrase* those facts,
handed the computed figures and told every number it writes must already be in
them — and scoring's confidence tags and support counts are then re-attached,
overriding whatever the model said.

I did it this way because the evaluation asks that every number trace back to
real postings, and an LLM asked to count 200 postings will produce a plausible
number, not a correct one. The structure means the same postings always yield
the same brief, the arithmetic is testable, and the agent can honestly say
"Low confidence, 4 postings" instead of bluffing. The cost is that insight
*shape* is fixed by my code rather than discovered by the model; a genuinely
novel pattern in the data will not surface.

Both routing decisions are conditional edges that read a value a node already
placed in state, so the edges make no model calls and no I/O. `enough_postings`
returns either the string `"broaden_search"` or the list of `Send` objects
directly, so one edge expresses both "retry" and "fan out into N parallel nodes".

It runs as a Streamlit app at <https://scout-flow.streamlit.app/>, where a
second tab draws this flow against the assessment's own reference chart with the
path a run took marked on it. A shared deployment shares one API quota, so a
visitor can supply their own keys instead. Those travel in LangGraph's
`config["configurable"]` rather than a module global or the environment:
Community Cloud serves every session from one process, so a global would let one
visitor's run pick up another's key, and `config` is the only channel that
reaches every node — the `Send` fan-out included — without being written to the
checkpointer, so a key never lands in a saved run.

## Human-in-the-loop

`clarify_with_user` calls `interrupt()` with the questions. LangGraph
checkpoints state, raises out of the run, and hands the payload back as
`result["__interrupt__"]`. The caller — CLI or Streamlit — collects answers and
resumes the **same `thread_id`** with `graph.invoke(Command(resume=answers),
config)`. On resume LangGraph re-executes the node from the top, and
`interrupt()` returns the answers instead of raising.

That re-entrancy is the part worth designing around: everything above the
`interrupt()` call runs twice, so in this node it is all pure reads.

A checkpointer is mandatory, and which one is not a detail — this is the one
thing I got wrong and only found by deploying. `MemorySaver` keeps a paused run
in process memory, which is fine locally and wrong the moment it is hosted:
Streamlit Community Cloud restarts an app when it sleeps, so a visitor who takes
a minute over the clarifying question comes back to a thread the checkpointer no
longer has. I assumed that would fail loudly. It does not. LangGraph begins a
fresh run with an empty request, which reaches the ambiguity check, finds
nothing to search, and pauses again asking about nothing — the visitor loops and
nothing is logged.

So `CHECKPOINT_DB` selects a SQLite checkpointer and the deployed app sets it,
which makes a pause survive a restart; the connection allows cross-thread use
because the `Send` fan-out runs nodes in threads, and uses WAL so a read during
a write does not block a run. The interface calls `thread_exists` before
resuming and tells the user the run expired rather than looping them. Both are
pinned by tests, one of which resumes across a rebuilt graph object to stand in
for a restarted process.

The checkpointer is wired with an explicit msgpack allowlist of my own Pydantic
models rather than LangGraph's permissive default, so the saver round-trips
exactly what I put in it and nothing else.

Two deliberate choices around the pause:

- **Deterministic rules win ties.** Ambiguity is assessed by the LLM *and* by
  rules (a role that is nothing but a bare profession noun; a location that is a
  whole state or country). If a rule fires and the model says "clear", the agent
  still pauses. A false pause costs the user ten seconds; a brief that silently
  blends civil and software engineering costs them a client conversation.
- **One round only.** If an answer is vague ("any", "not sure"), the agent takes
  the broadest reasonable reading, records it as an assumption in the brief, and
  carries on. Asking again annoys the user more than a disclosed assumption does.

A second, optional pause (`ENABLE_PLAN_APPROVAL=1`) lets the user approve or edit
the search plan before any API calls are spent.

## Failure modes

Honestly, where this gets things wrong. The first two I found by running it
against live Adzuna data rather than by reasoning about it, which is itself the
point: both were invisible against mock data.

1. **Skill frequencies understate the market, and the source cannot be fixed.**
   Adzuna's search endpoint returns a truncated description — a couple of hundred
   characters ending in an ellipsis — not the full advert. A live run over 37 Data
   Analyst postings in Bangalore put SQL in 11% of them, which for that role is
   plainly wrong: the extractor was reading snippets, and every snippet was
   sitting in the denominator dragging the share down. Postings without a full
   description are now excluded from the skill base and the base is printed
   alongside the figure, which makes the number honest. It does not make it
   complete: the missing text exists only on the employer's site and scraping is
   out of scope, so skill shares are floors.
2. **Relevance is the single point of failure.** One LLM judgement per posting
   sets `is_relevant`, and every figure is a count over those judgements. The
   first live run rejected 72 of 109 postings, because the analyser was judging
   relevance against the literal requested title while the planner was
   deliberately searching adjacent titles — the agent was discarding the postings
   it had gone looking for. Relevance is now judged against the plan's own title
   variants. But a systematic misjudgement still skews volume, skills *and* pay
   together, in the same direction, invisibly, and nothing reviews the
   exclusions. This is the first thing I would fix with more time.
3. **The outlook was measuring the wrong things.** It originally scored pay
   opacity and posting churn as signs of difficulty, and called Data Analyst in
   Bangalore "Hard to fill". Non-disclosure is the norm in Indian adverts, so
   that penalised a whole country; and churn in a market of reasonable size means
   the market is active, not scarce. Employer concentration was backwards too —
   the brief defines Competitive as "many employers chasing the same profile",
   and high concentration is the opposite. Those are now reported as caveats
   rather than scored. The deeper issue remains: this pipeline measures demand
   and has no candidate-side data, so a supply-side verdict is an inference.
4. **Binding generated prose to computed numbers is harder than it looks.** The
   model rewords each finding for readability. I first zipped its sentences onto
   the facts by position, and a live run produced a median salary tagged "Low
   confidence, 0 postings" because the model had merged two findings and shifted
   everything by a row. That one row destroys the whole premise of the design, and
   no unit test over mock data would have caught it. Findings now carry ids, the
   model returns its wording under the same id, and anything unmatched is
   discarded. The general lesson is the uncomfortable one: the guarantee was in my
   head, not in the code, until the data embarrassed it.
5. **A jobs API that guesses pay is a trap I nearly fell into.** Adzuna returns
   `salary_min` and `salary_max` with a `salary_is_predicted` flag — its own
   estimate when the employer published nothing. Treating those as disclosed
   would have inflated the disclosure rate and turned the median into a model of
   a model, which is the worst failure available here because a CSM quotes that
   band to a client. Predicted figures are now filtered in Python rather than
   left to the prompt, and the count of exclusions is reported.
6. **Advertised pay is not market pay, and the brief cannot correct for it.**
   The median is the midpoint of advertised bands from the minority who publish
   them. Publishers skew larger, more process-driven and more junior-heavy. The
   disclosure rate is reported so a reader can discount it, but a CSM quoting the
   band to a client is quoting a biased sample.
7. **One jobs source.** Adzuna's coverage varies by country and city. A thin
   result might be a thin market or thin coverage, and the agent cannot
   distinguish them.
8. **Skill merging is a dictionary, not understanding.** An unseen variant
   becomes its own entry and splits a count.
9. **Annualisation assumes 2080 hours** — wrong for contract and shift roles.
10. **The checkpoint store is a single SQLite file.** It survives a restart,
   which is what the hosted app needed, but it lives on one machine's disk: a
   redeploy wipes it, and a horizontally scaled deployment would not share it.
   `PostgresSaver` is the same swap again.
11. **The confidence thresholds are my judgement, not calibrated.** 25 postings
   and 50% share for "High" is defensible, but I have no ground truth saying a
   High-tagged insight is right more often than a Medium-tagged one.

## What's next

With more time, in the order I would actually do it:

1. **Measure relevance instead of trusting it.** The brief now prints a sample
   of exclusions with reasons, which lets a CSM spot-check. The next step is
   measurement: hand-label a few hundred postings and track precision and recall
   per role type, so the weakest link in the pipeline has a number against it.
2. **Second source and reconciliation.** Add a second jobs API and report where
   the two disagree. That turns "thin market or thin coverage?" from an
   unanswerable question into a visible signal.
3. **Calibrate the confidence tiers** against the labelled set rather than
   leaving them as my priors, and widen the salary treatment to report a
   disclosure-weighted interval instead of a plain midpoint median.
4. **Learn skill variants** instead of hard-coding them — cluster the long tail
   of unmatched skill strings across runs and promote recurring clusters into the
   alias map, with the mapping visible in the brief.
5. **Checkpointing that survives more than a restart.** SQLite covers the
   single-instance case; `PostgresSaver` plus a resume link the user can come
   back to would let a pause wait for a human for hours, on any instance.
6. **Time series.** Store each run in the `Store` and report direction, not just
   level — "median pay up 8% since September" is worth more to a CSM than any
   single snapshot, and the plumbing for it is already there.

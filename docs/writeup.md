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

## Human-in-the-loop

`clarify_with_user` calls `interrupt()` with the questions. LangGraph
checkpoints state, raises out of the run, and hands the payload back as
`result["__interrupt__"]`. The caller — CLI or Streamlit — collects answers and
resumes the **same `thread_id`** with `graph.invoke(Command(resume=answers),
config)`. On resume LangGraph re-executes the node from the top, and
`interrupt()` returns the answers instead of raising.

That re-entrancy is the part worth designing around: everything above the
`interrupt()` call runs twice, so in this node it is all pure reads. A
checkpointer is mandatory — without it there is nowhere to save the paused state
and nothing for `Command(resume=...)` to find. I wired `MemorySaver` with an
explicit msgpack allowlist of my own Pydantic models rather than LangGraph's
permissive default, so the saver round-trips exactly what I put in it.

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

Honestly, where this gets things wrong:

1. **Relevance is the single point of failure.** One LLM judgement per posting
   sets `is_relevant`, and every figure in the brief is a count over those
   judgements. A systematic misjudgement on an ambiguous title — "Analyst" at a
   bank, "Engineer" in sales engineering — skews volume, skills *and* pay at
   once, in the same direction, invisibly. There is no second opinion and no
   human review of what was excluded. This is the first thing I would fix.
2. **Advertised pay is not market pay, and the brief cannot correct for it.**
   The median is the midpoint of advertised bands from the minority of employers
   who publish them. Publishers skew larger, more process-driven and more
   junior-heavy. The brief reports the disclosure rate so a reader can discount
   it, but a CSM who quotes the band to a client is quoting a biased sample.
3. **One jobs source.** Adzuna's coverage varies a lot by country and city. A
   thin result might be a thin market or thin coverage, and the agent cannot
   distinguish them — it reports "Hard to fill" either way, which is wrong half
   the time in that scenario.
4. **Skill merging is a dictionary, not understanding.** Known variants collapse
   correctly; an unseen variant becomes its own entry and splits a count, which
   understates both halves.
5. **Annualisation assumes 2080 hours.** Straightforwardly wrong for contract,
   shift and part-time roles, and the error is silent beyond a line in the run
   notes.
6. **The suggested job title is weakly grounded.** It comes from the model with
   the analysis in front of it, but nothing checks that the suggested title
   actually attracts more applicants — there is no data in the pipeline that
   could answer that.
7. **In-memory checkpointing** means a restart loses an in-flight pause, so the
   deployed UI is not safe to leave a pause sitting in.
8. **The confidence thresholds are my judgement, not calibrated.** 25 postings
   and 50% share for "High" is a defensible guess; I have no ground truth that
   says a High-tagged insight is right more often than a Medium-tagged one.

## What's next

With more time, in the order I would actually do it:

1. **Make relevance auditable.** Have the brief carry the postings it excluded
   and why, so a CSM can spot-check. Then measure it: hand-label a few hundred
   postings and track precision and recall per role type, instead of trusting it.
2. **Second source and reconciliation.** Add a second jobs API and report where
   the two disagree. That turns "thin market or thin coverage?" from an
   unanswerable question into a visible signal.
3. **Calibrate the confidence tiers** against the labelled set rather than
   leaving them as my priors, and widen the salary treatment to report a
   disclosure-weighted interval instead of a plain midpoint median.
4. **Learn skill variants** instead of hard-coding them — cluster the long tail
   of unmatched skill strings across runs and promote recurring clusters into the
   alias map, with the mapping visible in the brief.
5. **Durable checkpointing** (`PostgresSaver`) plus a real resume URL, so a pause
   can wait for a human for hours rather than minutes.
6. **Time series.** Store each run in the `Store` and report direction, not just
   level — "median pay up 8% since September" is worth more to a CSM than any
   single snapshot, and the plumbing for it is already there.

# Demo walkthrough script — 2m 45s

Screen recording. Unlisted YouTube / Loom / Drive link.

**Before you hit record**

- `.env` set to a real model + `JOBS_PROVIDER=adzuna`, and **do one dry run** so
  nothing is cold.
- Two windows open: editor on `app/graph.py`, terminal in the repo root.
- Terminal font bumped up. They have to read it.
- Clear the terminal. Close Slack.

Say the numbers out loud — "twenty-five postings", "two retries". Vague demos
sound like vague thinking.

---

## 0:00–0:20 · What it is (talking over the README mermaid diagram)

> "This is the Talent Market Scout — a LangGraph agent that turns a hiring
> request into an evidence-backed market brief. Eleven nodes, two human-in-the-loop
> pauses, and two routing decisions made in the graph.
>
> The one design decision everything else follows from: **the LLM reads, and
> Python counts.** I'll show you why that matters at the end."

## 0:20–0:50 · The clear path

Run:

```bash
python cli.py "Data Analyst, Bangalore"
```

While it runs, talk over it:

> "This request is unambiguous, so `assess_ambiguity` routes straight past the
> pause. The planner produced three title variants — Data Analyst, Business
> Analyst, Analytics Analyst — and the model made one jobs-API tool call per
> variant and decided it had enough."

When the brief appears, point at the insights table:

> "Every insight carries a confidence tag and the number of postings behind it.
> This one's High on 31 postings; this one's Low on 6."

## 0:50–1:40 · The pause (the bit they're actually marking)

Run:

```bash
python cli.py "Engineer, Texas"
```

> "'Engineer' names no discipline and Texas could be the whole state or one city,
> so two rules fire and the graph pauses."

**Point at the code while it waits** — `app/nodes/clarify.py`:

> "This is `interrupt()`. LangGraph checkpoints the state, raises out of the run,
> and hands the payload back to my caller. I collect the answers and resume the
> *same thread id* with `Command(resume=...)`.
>
> On resume, LangGraph re-executes this node from the top and `interrupt()`
> returns the answers instead of raising. That re-entrancy is what you have to
> design around: everything above the interrupt call runs twice, so in this node
> it's all pure reads."

Type `software`, then `Austin`. Then point at the run log:

> "Role went from Engineer to Software Engineer, location from Texas to Austin,
> and it carried on from exactly where it paused."

## 1:40–2:05 · Edge cases, fast

```bash
python cli.py "Quantum Computing Researcher, Pune"
```

> "Niche role. First fetch is thin, so it broadens — wider date window, then it
> drops seniority qualifiers — twice, as the spec requires, and then continues
> with what it has rather than looping. It says so in the run notes and tags
> everything Low."

Point at the recommendations:

> "And notice it **refuses to recommend a salary band**. Only four postings
> disclosed pay. Quoting a band off four postings is the worst thing this agent
> could do to a CSM, so under eight disclosures it declines and says why."

## 2:05–2:35 · Why the numbers are trustworthy

Open `app/scoring.py`:

> "None of these numbers came from the model. The model extracts per-posting
> facts — is this relevant, which skills does it name, does it state pay and in
> what period. It's explicitly told not to count or average.
>
> Then this file — plain Python, unit-tested — computes the medians, the
> per-posting skill counts with variants merged, employer concentration, the
> confidence thresholds and the outlook score. The model gets one last turn to
> *phrase* those facts, and then I re-attach the confidence tags from here,
> overriding whatever it said.
>
> So the same postings always give the same brief, and I can point at any figure
> and name the postings behind it."

```bash
pytest -q
```

> "Fifty-six tests, no network needed — including pause-and-resume and the retry
> budget."

## 2:35–2:45 · Close

> "Known weak spot, and it's in the write-up: relevance is one LLM judgement per
> posting, and every number is a count over those judgements. A systematic
> misjudgement on an ambiguous title skews volume, skills and pay at once,
> invisibly. Making exclusions auditable is the first thing I'd build next."

---

## If you have to cut something

Cut **0:20–0:50** (the clear path) and open on the pause instead. The pause and
the determinism argument are what the rubric weights. Never cut the closing
limitation — "honest self-awareness about where your solution falls short" is in
the brief twice.

## Don't

- Don't read the brief out loud line by line. They can read.
- Don't apologise for anything. State a limitation flatly and move on.
- Don't say "as you can see". Say what it is.
- Don't go over three minutes. They said 2–3.

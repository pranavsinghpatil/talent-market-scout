# Live walkthrough prep

> "In the follow-up interview you will share your screen, run the agent on a role
> and location we give you on the spot, and explain its decisions."

So: it has to work on an unseen input, and you have to explain every line. This
file is for you, not for them — it is in the repo only because it is harmless,
and you can delete it before pushing if you'd rather.

---

## Before the call

- [ ] `.env` on a real model and `JOBS_PROVIDER=adzuna`, tested within the hour.
- [ ] Adzuna quota checked. Free tier is limited; don't burn it demoing.
- [ ] A fallback: if Adzuna is down mid-call, say so and switch
      `JOBS_PROVIDER=mock` in one line. Having a deterministic fallback *is* a
      good answer, not an excuse.
- [ ] Try three roles you haven't tried, in three countries. Especially a
      two-word role in a small city.
- [ ] Know your own numbers: 11 nodes, 2 pauses, 2 routing decisions, 56 tests,
      `MIN_POSTINGS=25`, `BATCH_SIZE=40`, 2 retries.

## The questions you will get

**"Walk me through your state."**
Open `app/state.py` and go field by field in phase order. Then land on the three
reducers and *why each one exists* — that is the answer they are listening for.
`postings` de-duplicates in the reducer so the no-duplicates invariant holds
regardless of which node writes; `batch_findings` appends so the reducer is the
`Send` fan-in; the log fields append so the audit trail survives every node.

**"Why a reducer instead of de-duplicating in the fetch node?"**
Because the fetch node runs up to three times and I didn't want correctness to
depend on each of them remembering. In the reducer it's an invariant of the
schema, not a convention.

**"Show me the interrupt."**
`app/nodes/clarify.py`. Checkpoint → raise → `__interrupt__` → collect answers →
`Command(resume=...)` on the **same thread_id** → node re-executes from the top →
`interrupt()` returns instead of raising. Then say the thing most people miss:
everything above the interrupt call runs twice, so it has to be idempotent.

**"What happens if I resume the wrong thread?"**
You get that thread's state. There's a test for it —
`test_resuming_the_wrong_thread_does_not_leak_state`.

**"Why both an LLM check and hard-coded rules for ambiguity? Isn't that
redundant?"**
It's deliberate asymmetry. The costs aren't symmetric: a false pause costs ten
seconds, a brief that silently blends civil and software engineering costs a
client conversation. So rules win ties, and the rules also keep the graph sane if
the model is unavailable.

**"Why doesn't the model compute the salary median?"**
Because it would produce a plausible number rather than a correct one, and
because the rubric asks that every number trace back to real postings. The model
extracts; `app/scoring.py` computes; the model gets one turn to phrase the
result; then I re-attach the confidence tags from scoring so it can't upgrade a
Low finding. Also: it's testable, and it's reproducible.

**"How did you pick the confidence thresholds?"**
Honestly: judgement, not calibration — and say so, it's in the write-up. The
*structure* is defensible though. Both support count and share are required, in
both directions: 40 of 1000 is a minority pattern, 3 of 4 is a high share of
nothing. Pay is gated on disclosure rather than volume, because 300 postings are
worthless if four state a salary.

**"What if there are 500 postings?"**
`MAX_POSTINGS=400` caps it as a cost guard, then `Send` fans out 10 parallel
batches of 40. Context use is a function of `BATCH_SIZE`, not market size. A
batch that fails is skipped and `merge_findings` reports how many postings were
lost.

**"What's wrong with it?"**
Lead with relevance: one LLM judgement per posting sets `is_relevant`, every
number is a count over those judgements, and a systematic misjudgement skews
volume, skills and pay together, invisibly. Then advertised-pay bias. Then
single-source coverage. Don't soften them, and don't list more than three
unprompted.

**"Why Streamlit and not a proper frontend?"**
Because the interesting problem was the pause, not the UI, and Streamlit makes
the point sharply: it re-runs the whole script on every interaction, so the
agent's position in the graph *can't* live in a Python variable. It lives in the
checkpointer, keyed by thread_id. That's the whole argument for LangGraph's
interrupt model in a web context.

**"Did you use AI to write this?"**
Yes, and say so plainly — the brief explicitly allows it and asks that you
understand every part. Then demonstrate it by answering the next question well.
The failure mode here is hedging.

## Where you are genuinely exposed

Be straight about these rather than getting caught:

- **`app/stub_llm.py`** — know exactly what it is: a regex test double so the
  suite runs with no key. It is *not* the agent. If they ask whether the samples
  came from it, the answer must be no, which means **regenerate the samples with
  real credentials before you submit**.
- **The `BriefNarrative` step** is the one place the model touches the output
  prose. Know precisely what it can and cannot change: wording yes, numbers no,
  confidence tags no, outlook verdict no.
- **`_stamp_currency` in `fetch.py`** infers currency from country code because
  Adzuna doesn't return it. That's an assumption; own it.
- **`infer_period`** guesses hourly vs monthly vs annual from magnitude when a
  posting gives a bare number. It's a heuristic, it's disclosed in run notes, and
  it will be wrong sometimes.

## Run this the morning of

```bash
pytest -q
python cli.py "Data Analyst, Bangalore"
python cli.py "Engineer, Texas"
streamlit run ui/streamlit_app.py
```

If anything is slow or flaky, fix it before the call rather than explaining it
during.

# Submission checklist

Delete this file before pushing if you'd rather not ship it.

## Must do before submitting

- [ ] **Get a Gemini key** — <https://aistudio.google.com/apikey> (free tier, no card).
      Put it in `.env` as `GOOGLE_API_KEY` and set
      `LLM_MODEL=google_genai:gemini-2.0-flash`.
- [ ] **Get an Adzuna key** — <https://developer.adzuna.com/> (free, instant).
      Set `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, `JOBS_PROVIDER=adzuna`.
- [ ] **Regenerate the samples with real credentials**: `make samples`.
      The committed ones are offline placeholders and `samples/GENERATED_WITH.txt`
      says so. Shipping placeholders would read as never having tested it for real.
- [ ] `make check` passes.
- [ ] `git grep -nE "AIza|[0-9a-f]{32}"` finds nothing, and `.env` is **not** tracked
      (`git status --porcelain | grep -c '\.env$'` should print `0`).
- [ ] The assessment PDF is **not** in the repo (the brief says so explicitly).
      `.gitignore` already excludes `*Assessment*.pdf`.
- [ ] Repo is **public**.
- [ ] Clone it into a fresh folder and follow your own README from scratch. If the
      setup steps don't work for you they won't work for them, and
      "someone else can set it up and run it" is 10% of the mark.

## Deliverables

| # | Item | Status |
|---|---|---|
| 1 | Public GitHub repo with README + `.env.example`, no secrets | |
| 2 | Two sample runs in `samples/` (clear + ambiguous), real credentials | |
| 3 | One-page write-up — `docs/writeup.md` | ready |
| 4 | 2–3 min demo walkthrough — script in `docs/demo-script.md` | record it |
| 5 | *Optional:* deployed link (Streamlit Community Cloud — see README) | |

## Submission message

> Hi <name>,
>
> My submission for the Talent Market Scout Agent assessment:
>
> - **Repo:** https://github.com/pranavsinghpatil/talent-market-scout
> - **Write-up:** https://github.com/pranavsinghpatil/talent-market-scout/blob/main/docs/writeup.md
> - **Demo walkthrough (2m45s):** <link>
> - **Live app:** <streamlit link>
>
> Built as an eleven-node LangGraph `StateGraph` with two human-in-the-loop
> pauses and both routing decisions made in the graph. The design choice I'd
> highlight: the LLM extracts per-posting facts and Python computes every
> number, so each figure in a brief traces back to specific postings and the
> same postings always produce the same brief.
>
> Also included: the `Send`-API parallel batch analysis, the optional
> plan-approval pause, a fallback model for malformed structured output, and
> the long-term-memory stretch goal. Known limitations are in the write-up.
>
> The repo runs with no API keys at all (`JOBS_PROVIDER=mock`,
> `LLM_MODEL=stub:offline`) if you want to see the graph work before setting
> anything up — `pytest -q` needs no network either.
>
> Happy to walk through any of it live.
>
> Thanks,
> Pranav

## Day-3 triage

If you run out of time, protect these in order — they carry 70% of the marks:

1. Both pauses working, resuming correctly (20%)
2. State and graph design clean and explainable (25%)
3. Every number traceable, confidence tags honest (20%)
4. README good enough for a stranger to run it (10%)

Cut, in this order: the deployed link, the plan-approval pause, sample run 3.
Never cut the write-up's failure-modes section.

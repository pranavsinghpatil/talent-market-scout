# Setup and trade-offs

Notes for anyone running this repo or reviewing it. The design reasoning lives
in [writeup.md](writeup.md); this file is the practical half.

The agent is deployed at **<https://scout-flow.streamlit.app/>** if you would
rather not install anything.

## Run it locally

```bash
./scripts/setup.sh     # creates .venv, installs deps, writes a working .env
make ui                # Streamlit interface at localhost:8501
```

Python 3.10 or newer; `setup.sh` checks the version before it does anything
else. Everything is pure Python and installs from `requirements.txt`.

**It runs with no API keys.** `setup.sh` writes an `.env` with offline
defaults, so the command above works on a fresh clone with nothing configured:
a deterministic stub stands in for the model and a fixture provider for the
jobs API. That is also how the test suite runs.

```bash
make test              # 86 tests, no network and no keys required
make clear             # a worked example that needs no clarification
make ambiguous         # one that pauses and asks
make niche             # one that broadens its search twice
```

`make help` lists the rest.

## Using live data

Live runs need a Gemini key and an Adzuna app id and key, both free tiers.
Put them in `.env`:

```
GOOGLE_API_KEY=...
ADZUNA_APP_ID=...
ADZUNA_APP_KEY=...
```

Other settings worth knowing, all optional and all documented in
`.env.example`:

| Variable | Effect |
| --- | --- |
| `CHECKPOINT_DB` | Path to a SQLite file for checkpoints. Unset, checkpoints stay in memory and do not survive a restart. The deployed app sets it. |
| `LLM_MODEL` | Provider-prefixed model string, e.g. `google_genai:gemini-2.5-flash`. |
| `ENABLE_PLAN_APPROVAL` | Adds a second pause so the search plan is approved before any postings are fetched. |
| `MIN_POSTINGS` | Evidence floor before the agent broadens its search. Default 25. |
| `MAX_BROADEN_RETRIES` | How many times it may broaden. Default 2. |

## Rate limits

The hosted app shares a single free-tier Gemini quota across every visitor, so
the sidebar takes a **bring-your-own-key** instead. Those keys are held for the
session only. They travel in LangGraph's `config["configurable"]` rather than a
module global or the environment — Streamlit Community Cloud serves every
session from one process, so a global would let one visitor's run pick up
another's key — and `config` is the one channel that reaches every node,
including the parallel `Send` fan-out, without being written to the
checkpointer, so a key never lands in a saved run.

Each run is independently capped at 12 tool calls, so a bad search plan burns a
bounded amount of quota rather than spiralling. Reaching the cap is reported in
the brief as an assumption, not swallowed.

## Trade-offs

**The model reads; Python counts.** The model extracts structured facts from
each posting and `app/scoring.py` computes every number that appears in the
brief. The model then gets one turn to phrase those facts, after which
confidence tags are re-attached by id over whatever it wrote and a guard checks
that no figure changed in the rewording. This is more moving parts than asking
for a summary, and it is the reason no number in the output is
model-generated.

**Three denominators, not one.** Demand confidence is measured over relevant
postings, skills coverage only over postings that actually named a skill, and
pay disclosure only over postings with a real advertised figure. Collapsing
them into one "sample size" was the first thing I tried and it made every
dimension look as weak as the weakest one.

**Predicted salaries are excluded from pay disclosure.** Adzuna flags
estimates with `salary_is_predicted`, and counting them as disclosure took one
sample from 60% to 15%. The lower figure is the true one.

**Descriptions arrive truncated.** The jobs API returns a snippet, not the
posting, so a skill mentioned late in a long description is invisible. The
brief reports the skills base it actually had rather than presenting a low
percentage as a finding about the market.

**Checkpoints are a local SQLite file.** It survives a restart, which is what
the hosted app needed, but it lives on one machine's disk: a redeploy wipes it
and a scaled deployment would not share it. `PostgresSaver` is the same swap
again and is listed in the write-up as next, not as done.

"""Talent Market Scout — web interface.

Run with:  streamlit run ui/streamlit_app.py

Three things this interface has to get right:

1. **Show the work while it happens.** A live run takes most of a minute. The
   graph is streamed with ``stream_mode="updates"`` so each node reports as it
   finishes, and the stage rail fills in. A spinner for fifty seconds tells the
   user nothing.

2. **Make the pause legible.** The agent stopping to ask is the signature
   behaviour, not an error state. It gets the one loud moment in the interface,
   and it says why it stopped before it asks anything.

3. **Show every number's base.** The brief's whole claim is that a figure is
   only worth what the evidence behind it is worth. So each finding carries its
   support as a visible proportion of the market analysed, and colour in this
   interface means confidence and nothing else.

Streamlit re-runs this whole script on every interaction, so the agent's
position in the graph cannot live in a Python variable. It lives in the
checkpointer, keyed by ``thread_id`` — which is the only thing kept in
``st.session_state``. That is the clearest argument for LangGraph's interrupt
model in a web context.
"""

from __future__ import annotations

import html
import os
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

# Streamlit Cloud supplies deployment secrets through st.secrets, not through
# the environment, while app.config reads os.getenv at import time. Bridge the
# two before that import runs, or a deployed copy silently has no keys.
# setdefault, so a real environment variable still wins locally.
try:
    for _key, _value in st.secrets.items():
        if isinstance(_value, str):
            os.environ.setdefault(_key, _value)
except Exception:  # noqa: BLE001 - no secrets file is the normal local case
    pass

from langgraph.types import Command  # noqa: E402

from app.config import settings  # noqa: E402
from app.credentials import Credentials, to_config  # noqa: E402
from app.graph import build_graph, thread_exists  # noqa: E402
from app.llm import first_credential_problem  # noqa: E402
from app.schemas import MarketBrief  # noqa: E402

st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="◴",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
#
# Colour is reserved for confidence. Nothing else in this interface is coloured,
# so a green edge always means "safe to share" and a brick edge always means
# "directional only" — the reader learns it once.

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&family=Inter:wght@400;500;600&display=swap');

:root{
  --paper:#fbfbf9; --ink:#15181d; --ink-2:#434b57; --ink-3:#6b7480;
  --rule:#e3e3dc; --rule-2:#f0f0ea;
  --high:#1f6f5c; --med:#9a6b16; --low:#8c3a32; --ask:#2e4a7d;
  --high-bg:#eef5f2; --med-bg:#f8f3e8; --low-bg:#f8eeec; --ask-bg:#eef1f7;
}

.stApp{background:var(--paper)}
.block-container{padding-top:2.2rem;padding-bottom:5rem;max-width:49rem}
[data-testid="stHeader"]{background:transparent}

html,body,[class*="st-"],.stMarkdown{color:var(--ink);
  font-family:Inter,system-ui,-apple-system,sans-serif;
  -webkit-font-smoothing:antialiased}

/* masthead ------------------------------------------------------------- */
.mast{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;
  padding-bottom:.7rem;border-bottom:1px solid var(--ink);margin-bottom:2.1rem}
.mast h1{font-family:Newsreader,Georgia,serif;font-weight:500;font-size:1.45rem;
  letter-spacing:-.01em;margin:0}
.mast .cfg{font-size:.72rem;color:var(--ink-3);letter-spacing:.01em;
  font-variant-numeric:tabular-nums;text-align:right;line-height:1.5}

/* lede ----------------------------------------------------------------- */
.lede{font-family:Newsreader,Georgia,serif;font-size:1.12rem;line-height:1.62;
  color:var(--ink-2);max-width:40ch;margin:0 0 1.9rem}

/* stage rail ----------------------------------------------------------- */
.rail{display:flex;gap:0;margin:.3rem 0 1.5rem;border-top:1px solid var(--rule);
  padding-top:.7rem}
.rail .st-item{flex:1;min-width:0;padding-right:.6rem}
.rail .st-item .bar{height:2px;background:var(--rule);margin-bottom:.45rem}
.rail .st-item.done .bar{background:var(--ink)}
.rail .st-item.now .bar{background:var(--ask)}
.rail .st-item .lbl{font-size:.72rem;color:var(--ink-3);white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis}
.rail .st-item.done .lbl{color:var(--ink-2)}
.rail .st-item.now .lbl{color:var(--ask);font-weight:600}
.railnote{font-size:.78rem;color:var(--ink-3);margin:-.9rem 0 1.6rem;
  font-variant-numeric:tabular-nums}

/* the pause ------------------------------------------------------------ */
.ask{border-left:3px solid var(--ask);background:var(--ask-bg);
  padding:1.15rem 1.3rem;margin:0 0 .4rem}
.ask .ttl{font-family:Newsreader,Georgia,serif;font-size:1.18rem;font-weight:500;
  margin:0 0 .35rem}
.ask .why{font-size:.88rem;color:var(--ink-2);margin:0;max-width:56ch;line-height:1.55}
.qhead{font-size:.95rem;font-weight:600;margin:1.3rem 0 .15rem}
.qwhy{font-size:.8rem;color:var(--ink-3);margin:0 0 .3rem}

/* brief header --------------------------------------------------------- */
.bhead{display:flex;align-items:flex-start;justify-content:space-between;
  gap:1.4rem;border-bottom:1px solid var(--ink);padding-bottom:.9rem;margin-bottom:1.3rem}
.bhead h2{font-family:Newsreader,Georgia,serif;font-weight:500;font-size:1.72rem;
  line-height:1.22;letter-spacing:-.015em;margin:0}
.bhead .date{font-size:.74rem;color:var(--ink-3);margin-top:.3rem}
.verdict{flex:none;text-align:right;max-width:19rem}
.verdict .v{font-size:1.02rem;font-weight:600;line-height:1.2;white-space:nowrap}
.verdict .vl{font-size:.68rem;color:var(--ink-3);margin-bottom:.15rem}
.v-fav{color:var(--high)} .v-comp{color:var(--med)} .v-hard{color:var(--low)}
.verdict .vwhy{font-size:.78rem;color:var(--ink-2);line-height:1.5;margin:.3rem 0 0}
.summary{font-family:Newsreader,Georgia,serif;font-size:1.1rem;line-height:1.66;
  margin:0 0 2rem;max-width:58ch}

/* findings ------------------------------------------------------------- */
.sechead{font-size:.8rem;font-weight:600;color:var(--ink);margin:0 0 .75rem;
  padding-bottom:.35rem;border-bottom:1px solid var(--rule)}
.find{border-left:3px solid var(--rule);padding:.05rem 0 .05rem 1rem;margin:0 0 1.15rem}
.find.c-High{border-left-color:var(--high)}
.find.c-Medium{border-left-color:var(--med)}
.find.c-Low{border-left-color:var(--low)}
.find .txt{font-family:Newsreader,Georgia,serif;font-size:1.02rem;line-height:1.56;
  margin:0 0 .5rem;max-width:58ch}
.find .meta{display:flex;align-items:center;gap:.6rem;font-size:.73rem;color:var(--ink-3)}
.find .tag{font-weight:600}
.find.c-High .tag{color:var(--high)}
.find.c-Medium .tag{color:var(--med)}
.find.c-Low .tag{color:var(--low)}
.gauge{flex:1;max-width:11rem;height:4px;background:var(--rule-2);position:relative}
.gauge span{position:absolute;inset:0 auto 0 0;display:block}
.find.c-High .gauge span{background:var(--high)}
.find.c-Medium .gauge span{background:var(--med)}
.find.c-Low .gauge span{background:var(--low)}
.find .base{font-variant-numeric:tabular-nums}

/* evidence ------------------------------------------------------------- */
.kv{display:flex;justify-content:space-between;gap:1rem;padding:.42rem 0;
  border-bottom:1px solid var(--rule-2);font-size:.88rem}
.kv .k{color:var(--ink-2)}
.kv .v{font-variant-numeric:tabular-nums;font-weight:500;text-align:right}
.skill{display:grid;grid-template-columns:9.5rem 1fr 3.2rem;gap:.7rem;
  align-items:center;padding:.26rem 0;font-size:.85rem}
.skill .nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.skill .tr{height:7px;background:var(--rule-2)}
.skill .fl{height:7px;background:var(--ink-2)}
.skill .pc{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink-3)}
.foot{font-size:.76rem;color:var(--ink-3);line-height:1.5;margin:.7rem 0 0;max-width:62ch}
.excl{font-size:.86rem;line-height:1.55;padding:.4rem 0;border-bottom:1px solid var(--rule-2)}
.excl b{font-weight:600}

/* the run view ---------------------------------------------------------- */
.gnode{display:grid;grid-template-columns:1.1rem 13rem 1fr 4.2rem;gap:.7rem;
  align-items:baseline;padding:.3rem 0;font-size:.86rem;border-bottom:1px solid var(--rule-2)}
.gnode .dot{color:var(--rule);line-height:1;font-size:.7rem}
.gnode .nm{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.8rem}
.gnode .ds{color:var(--ink-3);font-size:.82rem}
.gnode .ms{text-align:right;color:var(--ink-3);font-variant-numeric:tabular-nums;font-size:.78rem}
.gnode.ran .dot{color:var(--ink)}
.gnode.ran .nm{color:var(--ink);font-weight:600}
.gnode.ran .ds{color:var(--ink-2)}
.gnode.paused .dot,.gnode.paused .nm{color:var(--ask)}
.gnode.skipped{opacity:.42}
.gnode .rep{font-family:ui-monospace,monospace;font-size:.72rem;color:var(--ask)}
.dec{border-left:3px solid var(--ask);background:var(--ask-bg);padding:.7rem .9rem;
  margin:.5rem 0 .9rem;font-size:.87rem;line-height:1.55}
.dec .q{font-weight:600;display:block;margin-bottom:.15rem}
.dec .a{color:var(--ink-2)}
.tcall{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;
  padding:.28rem 0;border-bottom:1px solid var(--rule-2);display:flex;
  justify-content:space-between;gap:1rem}
.tcall .r{color:var(--ink-3);flex:none;font-variant-numeric:tabular-nums}

/* streamlit chrome ----------------------------------------------------- */
.stButton>button,[data-testid="stFormSubmitButton"] button,
[data-testid="stBaseButton-secondaryFormSubmit"],[data-testid="stBaseButton-secondary"]{
  border-radius:2px;border:1px solid var(--ink);background:var(--ink);
  color:var(--paper);font-weight:500;font-size:.88rem;padding:.44rem 1.35rem}
.stButton>button:hover,[data-testid="stFormSubmitButton"] button:hover{
  background:var(--ask);border-color:var(--ask);color:#fff}
.stButton>button *,[data-testid="stFormSubmitButton"] button *{
  color:var(--paper)!important;font-weight:500}
.stButton>button:hover *,[data-testid="stFormSubmitButton"] button:hover *{color:#fff!important}
.stDownloadButton>button *{color:var(--ink-2)!important}
/* no sidebar in this app; its collapsed control can render as a raw ligature */
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"]{display:none!important}
.stTextInput input,.stSelectbox div[data-baseweb="select"]>div{border-radius:2px}
div[data-testid="stForm"]{border:none;padding:0}
hr{border-color:var(--rule);margin:2rem 0}
[data-testid="stExpander"]{border:1px solid var(--rule);border-radius:2px;background:transparent}
.stDownloadButton>button{border-radius:2px;border:1px solid var(--rule);
  background:transparent;color:var(--ink-2);font-size:.82rem;font-weight:500}
.stDownloadButton>button:hover{border-color:var(--ink);color:var(--ink)}
[data-testid="stExpanderToggleIcon"],[data-testid="stIconMaterial"],
[data-testid="stTooltipHoverTarget"] svg{display:none!important}
[data-testid="stExpander"] summary,[data-testid="stExpander"] details>div:first-child{
  font-size:.88rem;font-weight:500}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

E = html.escape

# Acronyms and short forms that must not be title-cased into nonsense.
_KEEP_UPPER = {"ai", "ml", "bi", "qa", "it", "hr", "ui", "ux", "sre", "nlp", "api", "sql",
               "usa", "uk", "uae", "us", "eu", "nyc", "sf", "la", "dc"}


def as_title(text: str) -> str:
    """Title-case for display, leaving acronyms and existing casing alone.

    A request typed as "ai intern in hyderabad" should not be headed in lower
    case, but "AI" must not become "Ai" and "eBay" must stay "eBay".
    """
    words = []
    for word in (text or "").split():
        low = word.lower().strip(",.")
        if low in _KEEP_UPPER:
            words.append(word.upper())
        elif word[:1].isupper() or any(c.isupper() for c in word[1:]):
            words.append(word)  # already deliberate
        else:
            words.append(word.capitalize())
    return " ".join(words)

# ---------------------------------------------------------------------------
# Graph access
# ---------------------------------------------------------------------------

STAGES = ["Intake", "Clarify", "Plan", "Search", "Analyse", "Brief"]

# The graph in declaration order, with what each node is for. Nodes a run did
# not visit are still shown, greyed, so the whole architecture is legible from
# one screen rather than only the path that happened to be taken.
GRAPH_NODES: list[tuple[str, str]] = [
    ("intake_request", "Free text to a typed request"),
    ("assess_ambiguity", "Decide whether to pause"),
    ("clarify_with_user", "interrupt() — ask the user"),
    ("plan_search", "Title variants, location, window"),
    ("approve_plan", "interrupt() — approve the plan"),
    ("gather_postings", "Model-driven tool calling"),
    ("broaden_search", "Widen after a thin fetch"),
    ("analyse_batch", "Send fan-out, one per batch"),
    ("merge_findings", "Deterministic merge"),
    ("write_brief", "Facts plus wording"),
    ("render_markdown", "Brief to Markdown"),
]
NODE_STAGE = {
    "intake_request": 0, "assess_ambiguity": 0,
    "clarify_with_user": 1,
    "plan_search": 2, "approve_plan": 2,
    "gather_postings": 3, "broaden_search": 3,
    "analyse_batch": 4, "merge_findings": 4,
    "write_brief": 5, "render_markdown": 5,
}


@st.cache_resource
def get_graph():
    """One compiled graph per server process, so the checkpointer persists."""
    return build_graph()


def render_rail(target, reached: int, running: int | None, note: str = "") -> None:
    items = []
    for i, name in enumerate(STAGES):
        cls = "done" if i <= reached else ("now" if i == running else "")
        items.append(
            f'<div class="st-item {cls}"><div class="bar"></div>'
            f'<div class="lbl">{E(name)}</div></div>'
        )
    target.markdown(
        f'<div class="rail">{"".join(items)}</div>'
        + (f'<div class="railnote">{E(note)}</div>' if note else ""),
        unsafe_allow_html=True,
    )


def run_expired(config) -> bool:
    """True when the paused run this session points at no longer exists.

    Resuming a lost thread does not fail -- it quietly starts a fresh run with
    an empty request, which pauses again asking about nothing. Saying so is
    better than looping the visitor.
    """
    return not thread_exists(get_graph(), config)


def run_graph(payload, config) -> tuple[dict, dict | None]:
    """Stream the graph, reporting each node as it finishes.

    Returns ``(state, interrupt_payload)``. The state is read back from the
    checkpointer rather than accumulated here, so it is whatever the graph
    actually committed.
    """
    graph = get_graph()
    rail = st.empty()
    reached = -1
    counts: dict[str, int] = {}
    trace: list[dict] = st.session_state.setdefault("trace", [])
    render_rail(rail, reached, 0, "Starting")
    clock = time.perf_counter()

    try:
        for chunk in graph.stream(payload, config=config, stream_mode="updates"):
            for node, update in (chunk or {}).items():
                if node == "__interrupt__":
                    continue
                stage = NODE_STAGE.get(node)
                if stage is not None:
                    reached = max(reached, stage)
                counts[node] = counts.get(node, 0) + 1
                note = _progress_note(node, update, counts)
                now = time.perf_counter()
                trace.append({"node": node, "seconds": now - clock, "note": note})
                clock = now
                render_rail(rail, reached, min(reached + 1, len(STAGES) - 1), note)
    except Exception as exc:  # noqa: BLE001
        st.error(f"The run stopped: {exc}")

    snapshot = graph.get_state(config)
    pending = None
    for task in getattr(snapshot, "tasks", ()) or ():
        for interrupt in getattr(task, "interrupts", ()) or ():
            pending = getattr(interrupt, "value", None) or pending
    rail.empty()
    return dict(snapshot.values or {}), pending


def _progress_note(node: str, update, counts: dict[str, int]) -> str:
    """One line saying what just happened, in the user's terms."""
    u = update if isinstance(update, dict) else {}
    if node == "intake_request":
        req = u.get("hiring_request")
        return f"Reading the request: {req.role} in {req.location}" if req else "Reading the request"
    if node == "assess_ambiguity":
        amb = u.get("ambiguity")
        return "The request needs clarifying" if amb and amb.is_ambiguous else "The request is clear"
    if node == "plan_search":
        plan = u.get("search_plan")
        return f"Searching for: {', '.join(plan.title_variants)}" if plan else "Planning the search"
    if node == "gather_postings":
        return f"Fetched {len(u.get('postings') or [])} postings"
    if node == "broaden_search":
        return "Too few postings — widening the search"
    if node == "analyse_batch":
        return f"Reading postings, batch {counts.get(node, 1)}"
    if node == "merge_findings":
        a = u.get("analysis")
        return f"{a.relevant_postings} relevant of {a.total_analysed} analysed" if a else "Merging findings"
    if node == "write_brief":
        return "Writing the brief"
    return ""


def reset() -> None:
    """Clear the run. Credentials are deliberately kept, so a viewer who has
    supplied a key does not have to paste it again for their next brief."""
    for key in ("thread_id", "pending", "state", "request_text", "stage", "trace"):
        st.session_state.pop(key, None)


def credentials() -> Credentials:
    """This visitor's keys, or none, in which case the server's are used.

    Held in session state only: never written to disk, never put into graph
    state, and so never reaching the checkpointer.
    """
    return Credentials(
        llm_api_key=st.session_state.get("byok_llm_key", "").strip(),
        llm_model=st.session_state.get("byok_llm_model", "").strip(),
        adzuna_app_id=st.session_state.get("byok_adzuna_id", "").strip(),
        adzuna_app_key=st.session_state.get("byok_adzuna_key", "").strip(),
        _source="viewer",
    )


def run_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "user_id": st.session_state.get("user_id", "default"),
            **to_config(credentials()),
        }
    }


def server_has_keys() -> bool:
    jobs_ok = settings.jobs_provider == "mock" or bool(
        settings.adzuna_app_id and settings.adzuna_app_key
    )
    import os

    llm_ok = settings.llm_model.startswith("stub:") or any(
        os.getenv(v) for v in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    )
    return jobs_ok and llm_ok


def key_panel(expanded: bool, note: str = "") -> None:
    """Bring your own keys. Shown on demand, and after a quota or auth failure."""
    with st.expander("Use your own API keys", expanded=expanded):
        if note:
            st.markdown(note)
        st.caption(
            "Keys stay in this browser session. They are passed to the model and "
            "the jobs API for your runs only — never written to disk, never saved "
            "into a run, and not visible to anyone else using this app."
        )
        st.text_input(
            "LLM API key",
            type="password",
            key="byok_llm_key",
            help="Gemini: aistudio.google.com/apikey — free tier, no card.",
        )
        st.text_input(
            "Model",
            key="byok_llm_model",
            placeholder=settings.llm_model,
            help="provider:model, e.g. google_genai:gemini-2.5-flash, openai:gpt-4o-mini.",
        )
        c1, c2 = st.columns(2)
        with c1:
            st.text_input("Adzuna app id", key="byok_adzuna_id", type="password")
        with c2:
            st.text_input("Adzuna app key", key="byok_adzuna_key", type="password")
        st.caption("Free Adzuna key: developer.adzuna.com")
        supplied = credentials().describe()
        if supplied != "none":
            st.success(f"Using your own: {supplied}")


# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------

st.markdown(
    """<div class="mast"><h1>Talent Market Scout</h1></div>""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Stage 1 — the request
# ---------------------------------------------------------------------------

user_id = "default"

EXAMPLES = {
    "Data Analyst, Bangalore": "Clear request. Runs straight through.",
    "Engineer, Texas": "Ambiguous. The agent stops and asks you two questions.",
    "Quantum Computing Researcher, Pune": "Niche. Widens the search twice, then reports what little it found.",
}

if "thread_id" not in st.session_state:
    st.markdown(
        '<p class="lede">Turn a hiring request into a market brief you can hand '
        'to a client — with every figure traced back to the postings behind it.</p>',
        unsafe_allow_html=True,
    )
    with st.form("request", clear_on_submit=False):
        request = st.text_input(
            "Role and location",
            placeholder="Data Analyst, Bangalore",
            help="Add seniority or work mode if you have a preference.",
        )
        example = st.selectbox(
            "Or start from an example",
            options=["—", *EXAMPLES],
            format_func=lambda k: k if k == "—" else f"{k}  —  {EXAMPLES[k]}",
        )
        go = st.form_submit_button("Build the brief")

    keys_missing = not server_has_keys()
    if keys_missing:
        st.warning(
            "This deployment has no API keys configured, so runs will fail until "
            "you supply your own."
        )
    key_panel(
        expanded=keys_missing,
        note=(
            ""
            if keys_missing
            else "The shared keys on this deployment have a daily quota. If a run "
            "stops part-way, add your own here and it will use those instead."
        ),
    )
    with st.expander("Remembered preferences"):
        user_id = st.text_input(
            "Who is this run for",
            value="default",
            label_visibility="collapsed",
            help=(
                "The agent remembers reporting currency per country between runs. "
                "Use a different name to start from a clean slate."
            ),
        )
        st.caption(
            "The agent remembers reporting currency per country between runs. "
            "Use a different name to start from a clean slate."
        )

    if go:
        chosen = request.strip() or (example if example != "—" else "")
        if not chosen:
            st.warning("Enter a role and location, or pick an example.")
            st.stop()
        st.session_state["thread_id"] = str(uuid.uuid4())
        st.session_state["request_text"] = chosen
        st.session_state["user_id"] = user_id
        state, pending = run_graph(
            {"raw_request": chosen, "thread_user_id": user_id},
            run_config(st.session_state["thread_id"]),
        )
        st.session_state["state"] = state
        st.session_state["pending"] = pending
        st.rerun()
    st.stop()

config = run_config(st.session_state["thread_id"])

# ---------------------------------------------------------------------------
# Stage 2 — the pause
# ---------------------------------------------------------------------------

pending = st.session_state.get("pending")

if pending and pending.get("type") == "clarifying_questions":
    render_rail(st, 0, 1, f'Request: {st.session_state.get("request_text", "")}')
    st.markdown(
        f"""<div class="ask">
          <p class="ttl">The agent stopped to ask</p>
          <p class="why">{E(pending.get("reason", ""))}</p>
        </div>""",
        unsafe_allow_html=True,
    )
    with st.form("clarify"):
        answers: dict[str, str] = {}
        for q in pending.get("questions", []):
            st.markdown(f'<p class="qhead">{E(q["question"])}</p>', unsafe_allow_html=True)
            if q.get("why"):
                st.markdown(f'<p class="qwhy">{E(q["why"])}</p>', unsafe_allow_html=True)
            suggestions = [s for s in (q.get("suggested_answers") or []) if s]
            if suggestions:
                pick = st.radio(
                    q["question"],
                    options=[*suggestions, "Something else"],
                    horizontal=True,
                    key=f"r_{q['id']}",
                    label_visibility="collapsed",
                )
                typed = st.text_input(
                    "Your answer",
                    key=f"t_{q['id']}",
                    label_visibility="collapsed",
                    placeholder="Type your own answer",
                )
                answers[q["id"]] = typed.strip() or ("" if pick == "Something else" else pick)
            else:
                answers[q["id"]] = st.text_input(
                    q["question"], key=f"t_{q['id']}", label_visibility="collapsed"
                ).strip()
        st.markdown("")
        resume = st.form_submit_button("Continue the run")

    st.caption(
        "Leave an answer blank and the agent takes the broadest reading, then records "
        "that assumption in the brief."
    )

    if resume:
        if run_expired(config):
            st.error(
                "This run has expired — the app restarted while it was waiting for "
                "your answer, so there is nothing left to resume. Start a new brief "
                "and it will ask again."
            )
            if st.button("Start a new brief", type="primary"):
                reset()
                st.rerun()
            st.stop()
        state, nxt = run_graph(Command(resume=answers), config)
        st.session_state["state"] = state
        st.session_state["pending"] = nxt
        st.rerun()
    st.stop()

if pending and pending.get("type") == "plan_approval":
    render_rail(st, 1, 2, f'Request: {st.session_state.get("request_text", "")}')
    plan = pending.get("plan", {})
    st.markdown(
        f"""<div class="ask">
          <p class="ttl">Approve the search before it runs</p>
          <p class="why">{E(plan.get("rationale", ""))}</p>
        </div>""",
        unsafe_allow_html=True,
    )
    with st.form("plan"):
        titles = st.text_input(
            "Job titles to search", value=", ".join(plan.get("title_variants", []))
        )
        col_a, col_b = st.columns([2, 1])
        location = col_a.text_input("Location", value=plan.get("location_query", ""))
        days = col_b.number_input(
            "Posted within (days)", min_value=1, max_value=365, value=int(plan.get("days_old", 30))
        )
        c1, c2 = st.columns(2)
        approve = c1.form_submit_button("Search as proposed")
        amend = c2.form_submit_button("Search with my changes")

    if approve or amend:
        if run_expired(config):
            st.error(
                "This run has expired — the app restarted while it was waiting for "
                "your approval. Start a new brief and it will ask again."
            )
            if st.button("Start a new brief", type="primary"):
                reset()
                st.rerun()
            st.stop()
        payload: dict = {"approved": True}
        if amend:
            payload = {
                "approved": False,
                "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                "location_query": location.strip(),
                "days_old": int(days),
            }
        state, nxt = run_graph(Command(resume=payload), config)
        st.session_state["state"] = state
        st.session_state["pending"] = nxt
        st.rerun()
    st.stop()

# ---------------------------------------------------------------------------
# Stage 3 — the brief
# ---------------------------------------------------------------------------

state = st.session_state.get("state") or {}
brief: MarketBrief | None = state.get("brief")
markdown = state.get("brief_markdown", "")

problem = first_credential_problem(state.get("errors") or [])
if problem == "rate_limit":
    st.warning(
        "Part of this run hit the model's rate limit, so some findings may be "
        "missing or thinner than they should be. Add your own key and run it again."
    )
    key_panel(expanded=True)
elif problem == "auth":
    st.error(
        "The model rejected the API key in use. Add a working key to continue."
    )
    key_panel(expanded=True)

if brief is None:
    st.warning("No brief was produced for this request.")
    with st.expander("Run log"):
        for line in state.get("run_log", []):
            st.text(line)
    st.stop()

a = brief.analysis
VCLASS = {"Favourable": "v-fav", "Competitive": "v-comp", "Hard to fill": "v-hard"}


def graph_svg(ran: dict[str, list[float]], facts: dict) -> str:
    """Draw the agent as the assessment's own reference flow, with this run on it.

    Deliberately laid out and worded to match the flow chart in the brief, step
    for step, so the two can be read side by side. Each box carries the brief's
    label and, under it, the node in this graph that implements it. Edge labels
    use the brief's words and are completed with what this run actually did --
    "no, asked 2 questions", "yes, 41 of a 25 minimum".
    """
    INK, GREY, BLUE, PAPER, FAINT = "#15181d", "#b9b9b2", "#2e4a7d", "#fbfbf9", "#8e8e86"
    W = 596
    SX, SW = 34, 252          # spine
    BX, BW = 330, 208         # branch column
    scx, bcx = SX + SW / 2, BX + BW / 2

    def took(n): return n in ran

    def box(x, y, w, h, title, node, on, *, pause=False, faint=False):
        stroke = GREY if not on else (BLUE if pause else INK)
        if faint and not on:
            stroke = "#dcdcd5"
        dash = "" if on else ' stroke-dasharray="3 3"'
        fill = "#eef1f7" if (on and pause) else PAPER
        tcol = stroke if on else FAINT
        mult = ""
        if on and len(ran.get(node.split()[0], [])) > 1:
            mult = f' <tspan fill="{BLUE}" font-size="10.5">x{len(ran[node.split()[0]])}</tspan>'
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="1" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{1.4 if on else 1}"{dash}/>'
            f'<text x="{x + 12}" y="{y + 19}" font-family="Inter,sans-serif" font-size="12.5" '
            f'font-weight="{600 if on else 400}" fill="{tcol}">{title}</text>'
            f'<text x="{x + 12}" y="{y + 34}" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" '
            f'font-size="10" fill="{tcol if on else "#c4c4bc"}" opacity="{1 if on else .9}">'
            f'{node}{mult}</text>'
        )

    def diamond(cy, title, node, on):
        hw, hh = 132, 31
        stroke = INK if on else GREY
        return (
            f'<path d="M{scx} {cy - hh} L{scx + hw} {cy} L{scx} {cy + hh} L{scx - hw} {cy} Z" '
            f'fill="{PAPER}" stroke="{stroke}" stroke-width="1.4"/>'
            f'<text x="{scx}" y="{cy + 4}" text-anchor="middle" font-family="Inter,sans-serif" '
            f'font-size="12.5" font-weight="600" fill="{stroke}">{title}</text>'
            f'<text x="{scx}" y="{cy + hh + 13}" text-anchor="middle" '
            f'font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="9" '
            f'fill="{FAINT}">{node}</text>'
        )

    def path(d, on, arrow=True, width=1.4):
        stroke = INK if on else GREY
        dash = "" if on else ' stroke-dasharray="3 3"'
        head = ' marker-end="url(#ar)"' if arrow else ""
        return (f'<path d="{d}" fill="none" stroke="{stroke}" '
                f'stroke-width="{width if on else 1}"{dash}{head}/>')

    def label(x, y, text, on, anchor="start"):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Inter,sans-serif" '
                f'font-size="10.5" fill="{INK if on else FAINT}">{text}</text>')

    paused, broadened = facts["paused"], facts["broadened"]
    g: list[str] = []

    # ---- geometry, top to bottom, matching the brief's chart ----
    y_intake, H = 10, 46
    y_d1 = 118                      # centre of "Request clear?"
    y_pause = 128
    y_plan = 216
    y_approve = 218                 # beyond the reference flow, drawn quietly
    y_fetch = 292
    y_d2 = 414                      # centre of "Enough postings?"
    y_broaden = 424
    y_analyse = 512
    y_write = 588
    y_out = 664

    # spine edges
    g.append(path(f"M{scx} {y_intake + H} L{scx} {y_d1 - 30}", True))
    g.append(path(f"M{scx} {y_d1 + 30} L{scx} {y_plan}", not paused))
    g.append(label(scx + 8, y_d1 + 62, "yes", not paused))
    g.append(path(f"M{scx} {y_plan + H} L{scx} {y_fetch}", True))
    g.append(path(f"M{scx} {y_fetch + H} L{scx} {y_d2 - 30}", True))
    g.append(path(f"M{scx} {y_d2 + 30} L{scx} {y_analyse}", True))
    g.append(path(f"M{scx} {y_analyse + H} L{scx} {y_write}", True))
    g.append(path(f"M{scx} {y_write + H} L{scx} {y_out}", True))

    # decision 1 -> pause -> back to the spine
    g.append(path(f"M{scx + 132} {y_d1} L{BX} {y_pause + H / 2}", paused))
    g.append(label(scx + 138, y_d1 - 8, facts["d1_label"], paused))
    g.append(path(f"M{bcx} {y_pause + H} L{bcx} {y_plan - 16} L{scx} {y_plan - 16} L{scx} {y_plan}", paused))
    g.append(label(bcx - 8, y_plan - 22, "resume with answers", paused, anchor="end"))

    # decision 2 -> broaden -> fetch again
    g.append(path(f"M{scx + 132} {y_d2} L{BX} {y_broaden + H / 2}", broadened))
    g.append(label(scx + 138, y_d2 - 8, facts["d2_too_few"], broadened))
    g.append(label(scx + 8, y_d2 + 62, facts["d2_enough"], True))
    lane = BX + BW + 18
    g.append(path(f"M{BX + BW} {y_broaden + H / 2} L{lane} {y_broaden + H / 2} "
                  f"L{lane} {y_fetch + H / 2} L{SX + SW} {y_fetch + H / 2}", broadened))
    g.append(label(lane - 4, (y_broaden + y_fetch) / 2 + 30, "fetch again", broadened, anchor="end"))

    # optional second pause, clearly outside the reference flow
    g.append(path(f"M{SX + SW} {y_plan + 16} L{BX} {y_approve + 17}", took("approve_plan"), width=1))
    g.append(path(f"M{bcx} {y_approve + 34} L{bcx} {y_fetch + H / 2} L{SX + SW} {y_fetch + H / 2}",
                  took("approve_plan"), width=1))

    # ---- boxes ----
    g.append(box(SX, y_intake, SW, H, "Intake hiring request", "intake_request", took("intake_request")))
    g.append(diamond(y_d1, "Request clear?", "assess_ambiguity \u2192 needs_clarification",
                     took("assess_ambiguity")))
    g.append(box(BX, y_pause, BW, H, "Pause: ask the user", "clarify_with_user", paused, pause=True))
    g.append(box(SX, y_plan, SW, H, "Plan the search", "plan_search", took("plan_search")))
    g.append(box(BX, y_approve, BW, 34, "Approve the plan", "approve_plan (optional)",
                 took("approve_plan"), pause=True, faint=True))
    g.append(box(SX, y_fetch, SW, H, "Fetch postings", "gather_postings", took("gather_postings")))
    g.append(diamond(y_d2, "Enough postings?", "enough_postings (conditional edge)", True))
    g.append(box(BX, y_broaden, BW, H, "Broaden the search", "broaden_search", broadened))
    g.append(box(SX, y_analyse, SW, H, "Analyse in batches", "analyse_batch", took("analyse_batch")))
    g.append(box(SX, y_write, SW, H, "Write the brief", "write_brief", took("write_brief")))
    g.append(box(SX, y_out, SW, H, "Market brief", "merge_findings + render_markdown",
                 took("render_markdown")))

    return (
        f'<svg viewBox="0 0 {W} 726" width="100%" style="max-width:{W}px;margin:.3rem 0 .5rem" '
        f'role="img" aria-label="The assessment reference flow with this run marked on it">'
        f'<defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6.5" '
        f'markerHeight="6.5" orient="auto"><path d="M0 1 L7 4 L0 7 z" fill="{INK}"/></marker></defs>'
        + "".join(g) + "</svg>"
    )


def render_run_view() -> None:
    """What the graph actually did: the path, the decisions, the calls, the state.

    The brief is what a CSM reads. This is what an engineer reads -- the two
    routing decisions the graph makes, which nodes ran and which did not, every
    jobs-API call with its arguments, and the typed state the run ended on.
    """
    trace = st.session_state.get("trace") or []
    ran: dict[str, list[float]] = {}
    for step in trace:
        ran.setdefault(step["node"], []).append(step["seconds"])

    total = sum(sum(v) for v in ran.values())
    c1, c2, c3 = st.columns(3)
    c1.metric("Nodes executed", len(trace))
    c2.metric("Graph time", f"{total * 1000:.0f}ms" if total < 1 else f"{total:.1f}s")
    c3.metric("Jobs API calls", len(state.get("tool_calls_made") or []))

    st.markdown('<div class="sechead" style="margin-top:1.4rem">The flow, and the path this run took</div>',
                unsafe_allow_html=True)
    st.caption(
        "Laid out to match the reference flow in the assessment brief, step for step. "
        "Each box carries the brief's label and the node that implements it."
    )
    rn0 = brief.run_notes
    n_questions = len(rn0.questions_asked)
    st.markdown(
        graph_svg(
            ran,
            {
                "paused": bool(n_questions),
                "broadened": bool(rn0.broadened),
                "d1_label": (
                    f"no, asked {n_questions} question{'s' if n_questions != 1 else ''}"
                    if n_questions else "no"
                ),
                "d2_too_few": (
                    f"too few, broadened {len(rn0.broadened)}x" if rn0.broadened else "too few"
                ),
                "d2_enough": (
                    f"retries used up, continued with {rn0.postings_fetched}"
                    if rn0.broadened
                    else f"yes, {rn0.postings_fetched} \u2265 {settings.min_postings} minimum"
                ),
            },
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="foot">Solid is executed, dashed is declared but this run did not route '
        'through it. Blue boxes call interrupt(). Approving the plan is a second pause '
        'beyond the reference flow, off unless ENABLE_PLAN_APPROVAL is set.</p>',
        unsafe_allow_html=True,
    )

    # --- the two routing decisions the assessment asks for ----------------
    st.markdown('<div class="sechead" style="margin-top:1.8rem">The two routing decisions</div>',
                unsafe_allow_html=True)
    rn_local = brief.run_notes
    paused = bool(rn_local.questions_asked)
    if paused:
        answer = (
            "Paused. "
            + " ".join(f"Asked: {q}" for q in rn_local.questions_asked)
        )
    else:
        answer = "Did not pause — the role and location were specific enough to search as given."
    st.markdown(
        f'<div class="dec"><span class="q">Request clear? &nbsp;→&nbsp; '
        f'{"No" if paused else "Yes"}</span>'
        f'<span class="a">{E(answer)}</span></div>',
        unsafe_allow_html=True,
    )

    attempts = rn_local.fetch_attempts
    fetched = rn_local.postings_fetched
    if rn_local.broadened:
        detail = (
            f"Broadened {len(rn_local.broadened)} time(s) before continuing: "
            + "; ".join(rn_local.broadened)
            + f". Final fetch returned {fetched} postings over {attempts} attempt(s)."
        )
        verdict = "No — broadened and fetched again"
    else:
        detail = (
            f"{fetched} postings on the first fetch, at or above the "
            f"{settings.min_postings} minimum, so the run went straight to analysis."
        )
        verdict = "Yes"
    st.markdown(
        f'<div class="dec"><span class="q">Enough postings? &nbsp;→&nbsp; {E(verdict)}</span>'
        f'<span class="a">{E(detail)}</span></div>',
        unsafe_allow_html=True,
    )

    # --- what the model asked the jobs API for ----------------------------
    tool_calls = state.get("tool_calls_made") or []
    if tool_calls:
        st.markdown('<div class="sechead" style="margin-top:1.8rem">Jobs API calls the model chose</div>',
                    unsafe_allow_html=True)
        rows = []
        for call in tool_calls:
            if "->" in call:
                left, _, right = call.rpartition("->")
            else:
                left, right = call, ""
            rows.append(
                f'<div class="tcall"><span>{E(left.strip())}</span>'
                f'<span class="r">{E(right.strip())}</span></div>'
            )
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.markdown(
            '<p class="foot">The jobs API is bound to the model as a LangChain tool; '
            'the model decides how many calls to make and with what arguments. A '
            'deterministic fallback runs the plan directly if it makes none.</p>',
            unsafe_allow_html=True,
        )

    # --- the typed state the run ended on ---------------------------------
    st.markdown('<div class="sechead" style="margin-top:1.8rem">Graph state at the end</div>',
                unsafe_allow_html=True)
    req = state.get("hiring_request")
    plan = state.get("search_plan")
    fields = [
        ("raw_request", state.get("raw_request", "")),
        ("hiring_request.role", getattr(req, "role", "")),
        ("hiring_request.location", getattr(req, "location", "")),
        ("hiring_request.country_code", getattr(req, "country_code", "")),
        ("search_plan.title_variants", ", ".join(getattr(plan, "title_variants", []) or [])),
        ("search_plan.days_old", getattr(plan, "days_old", "")),
        ("postings (deduped)", len(state.get("postings") or [])),
        ("fetch_attempts", state.get("fetch_attempts", 0)),
        ("batch_findings", len(state.get("batch_findings") or [])),
        ("clarification_rounds", state.get("clarification_rounds", 0)),
    ]
    st.markdown(
        "".join(
            f'<div class="kv"><span class="k">{E(k)}</span>'
            f'<span class="v">{E(str(v)) if str(v) else "—"}</span></div>'
            for k, v in fields
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="foot">postings carries a reducer that de-duplicates on merge, so the '
        'count holds across repeated fetches; batch_findings is appended to by every '
        'parallel analysis node, which is how the fan-in works without a collection step.</p>',
        unsafe_allow_html=True,
    )

    with st.expander("Full run log"):
        for line in state.get("run_log", []):
            st.text(line)


tab_brief, tab_run = st.tabs(["Brief", "How it ran"])

with tab_run:
    render_run_view()

with tab_brief:
    st.markdown(
        f"""<div class="bhead">
          <div>
            <h2>{E(as_title(brief.role))} in {E(as_title(brief.location))}</h2>
            <div class="date">Brief generated {brief.generated_on.isoformat()}</div>
          </div>
          <div class="verdict">
            <div class="vl">Hiring outlook</div>
            <div class="v {VCLASS.get(brief.hiring_outlook.verdict, '')}">
              {E(brief.hiring_outlook.verdict)}</div>
            <p class="vwhy">{E(brief.hiring_outlook.reason)}</p>
          </div>
        </div>
        <p class="summary">{E(brief.summary)}</p>""",
        unsafe_allow_html=True,
    )

    # --- findings, each showing its own evidence base -------------------------
    if brief.insights:
        base = max(a.relevant_postings, 1) if a else 1
        rows = ['<div class="sechead">Findings</div>']
        for ins in brief.insights:
            pct = min(100, round(100 * ins.supporting_postings / base))
            rows.append(
                f'<div class="find c-{ins.confidence}">'
                f'<p class="txt">{E(ins.statement)}</p>'
                f'<div class="meta"><span class="tag">{E(ins.confidence)}</span>'
                f'<span class="gauge"><span style="width:{pct}%"></span></span>'
                f'<span class="base">{ins.supporting_postings:,} of {base:,} postings</span>'
                f'</div></div>'
            )
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.markdown(
            '<p class="foot">The bar is the share of analysed postings behind each finding. '
            'Confidence is set from that count and its share, not from the wording.</p>',
            unsafe_allow_html=True,
        )

    # --- recommendations ------------------------------------------------------
    rec = brief.recommendations
    st.markdown('<div class="sechead" style="margin-top:2rem">What to do with it</div>',
                unsafe_allow_html=True)
    band = (
        f"{rec.salary_currency or ''} {rec.salary_band_low:,.0f} – {rec.salary_band_high:,.0f}"
        if rec.salary_band_low is not None and rec.salary_band_high is not None
        else "Not enough disclosed pay to quote a band"
    )
    rec_rows = [
        f'<div class="kv"><span class="k">Advertise it as</span><span class="v">{E(rec.suggested_job_title)}</span></div>',
        f'<div class="kv"><span class="k">Salary band, per year</span><span class="v">{E(band)}</span></div>',
    ]
    if rec.lead_skills:
        rec_rows.append(
            f'<div class="kv"><span class="k">Lead the advert with</span>'
            f'<span class="v">{E(", ".join(rec.lead_skills))}</span></div>'
        )
    st.markdown("".join(rec_rows), unsafe_allow_html=True)
    seen_notes: list[str] = []
    for note in rec.notes:
        # The model often restates the computed caveat; show it once.
        if any(note[:40].lower() in prev.lower() or prev[:40].lower() in note.lower()
               for prev in seen_notes):
            continue
        seen_notes.append(note)
        st.markdown(f'<p class="foot">{E(note)}</p>', unsafe_allow_html=True)

    # --- evidence -------------------------------------------------------------
    if a:
        st.markdown('<div class="sechead" style="margin-top:2rem">Evidence</div>',
                    unsafe_allow_html=True)
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown("**Demand**")
            kv = [
                ("Relevant postings", f"{a.relevant_postings:,} of {a.total_analysed:,} analysed"),
                ("Distinct employers", f"{a.distinct_employers:,}"),
            ]
            if a.recency_days_median is not None:
                kv.append(("Median posting age", f"{a.recency_days_median:.0f} days"))
            if a.top_employers:
                kv.append(("Most active", f"{a.top_employers[0].employer} ({a.top_employers[0].postings})"))
            st.markdown(
                "".join(
                    f'<div class="kv"><span class="k">{E(k)}</span><span class="v">{E(v)}</span></div>'
                    for k, v in kv
                ),
                unsafe_allow_html=True,
            )

        with right:
            st.markdown("**Pay**")
            s = a.salary
            kv = []
            if s.median is not None:
                cur = f"{s.currency} " if s.currency else ""
                kv.append(("Median, per year", f"{cur}{s.median:,.0f}"))
                if s.p25 is not None and s.p75 is not None:
                    kv.append(("Middle 50%", f"{cur}{s.p25:,.0f} – {s.p75:,.0f}"))
            else:
                kv.append(("Median, per year", "Not disclosed"))
            kv.append(
                ("Employers disclosing", f"{s.disclosed_postings:,} of {a.relevant_postings:,} ({s.disclosure_rate:.0%})")
            )
            if a.predicted_salaries_ignored:
                kv.append(("API estimates excluded", f"{a.predicted_salaries_ignored:,}"))
            st.markdown(
                "".join(
                    f'<div class="kv"><span class="k">{E(k)}</span><span class="v">{E(v)}</span></div>'
                    for k, v in kv
                ),
                unsafe_allow_html=True,
            )

        # skills, as a measure rather than a table
        if a.top_skills:
            st.markdown("")
            st.markdown("**Most requested skills**")
            top = a.top_skills[:10]
            widest = max((s.share for s in top), default=1) or 1
            st.markdown(
                "".join(
                    f'<div class="skill"><span class="nm">{E(s.skill)}</span>'
                    f'<span class="tr"><span class="fl" style="display:block;'
                    f'width:{max(2, round(100 * s.share / widest))}%"></span></span>'
                    f'<span class="pc">{s.share:.0%}</span></div>'
                    for s in top
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<p class="foot">Counted once per posting, over the '
                f'{a.postings_naming_skills:,} postings that named at least one skill. '
                f'The jobs API returns truncated snippets for most adverts, so these shares '
                f'are floors, not estimates.</p>',
                unsafe_allow_html=True,
            )

    # --- the audit trail ------------------------------------------------------
    rn = brief.run_notes
    st.markdown('<div class="sechead" style="margin-top:2rem">How this was produced</div>',
                unsafe_allow_html=True)

    if rn.questions_asked:
        with st.expander(f"Questions the agent asked ({len(rn.questions_asked)})", expanded=False):
            for q, ans in zip(rn.questions_asked, rn.answers_given + [""] * len(rn.questions_asked)):
                st.markdown(f"**{q}**")
                st.markdown(ans.split(": ", 1)[-1] if ans else "_no answer given_")

    if rn.excluded_examples:
        with st.expander(
            f"Postings excluded as off-role ({brief.analysis.irrelevant_postings if brief.analysis else 0})"
        ):
            st.caption("A sample, so the agent's relevance judgement can be checked rather than trusted.")
            st.markdown(
                "".join(f'<div class="excl">{E(x)}</div>' for x in rn.excluded_examples),
                unsafe_allow_html=True,
            )

    with st.expander("Assumptions and data quality"):
        items = [*rn.assumptions, *rn.data_quality_warnings, *rn.broadened]
        if items:
            for item in items:
                st.markdown(f"- {item}")
        else:
            st.markdown("_No assumptions were needed._")
        st.caption(
            f"{rn.postings_fetched:,} postings fetched over {rn.fetch_attempts} "
            f"search attempt(s); {rn.postings_analysed:,} analysed."
        )
        if rn.errors:
            st.markdown("**Errors handled during the run**")
            for err in rn.errors:
                st.markdown(f"- {err}")

    # --- take it away ---------------------------------------------------------
    st.markdown("")
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.download_button("Markdown", markdown, file_name="market-brief.md", mime="text/markdown")
    c2.download_button(
        "JSON", brief.model_dump_json(indent=2), file_name="market-brief.json", mime="application/json"
    )
    if c3.button("Start a new brief", use_container_width=True):
        reset()
        st.rerun()

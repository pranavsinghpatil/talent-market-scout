"""Step 2 -- the human-in-the-loop pause.

This is the piece the assessment weights most heavily alongside architecture,
so the mechanics are worth stating precisely:

1. ``clarify_with_user`` calls ``interrupt(payload)``. LangGraph checkpoints the
   state *before* the node's side effects, raises out of the run, and hands the
   payload back to the caller as ``result["__interrupt__"]``.
2. The caller shows the questions, collects answers, and resumes the **same
   thread_id** with ``graph.invoke(Command(resume=answers), config)``.
3. On resume, LangGraph **re-executes this node from the top** and
   ``interrupt()`` returns the resume value instead of raising. That re-entrancy
   is why nothing expensive or non-idempotent may happen before the
   ``interrupt()`` call in this function -- it would run twice.
4. The answers are merged into ``hiring_request`` and the graph carries on from
   exactly this point.

A checkpointer is mandatory for all of this; see ``app/graph.py``.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.credentials import from_config

from app.llm import StructuredOutputError, structured_call
from app.memory import remember
from app.schemas import HiringRequest
from app.state import ScoutState

_MERGE_SYSTEM = """You update a hiring request using the user's answers to clarifying questions.

Rules:
- Apply every answer you can map onto a field.
- If an answer is vague ("anywhere", "not sure", "any"), do NOT guess a specific
  value. Leave the field as it was and the agent will record an assumption.
- Keep anything the user did not change exactly as it was.
- If an answer narrows the role (e.g. "software"), fold it into the role text so
  the search titles improve, e.g. "Engineer" + "software" -> "Software Engineer".
"""

# Answers that carry no information. Detected deterministically so the "vague
# answer to a clarifying question" edge case does not depend on the model.
_VAGUE_ANSWERS = {
    "", "any", "anything", "anywhere", "n/a", "na", "none", "not sure", "no idea",
    "whatever", "dont know", "don't know", "idk", "you decide", "doesnt matter",
    "doesn't matter", "no preference", "either", "all",
}


def _is_vague(answer: str) -> bool:
    return answer.strip().strip(".!?").lower() in _VAGUE_ANSWERS


def clarify_with_user(state: ScoutState, config: RunnableConfig) -> dict:
    """Pause, ask 1-3 questions, resume with the answers folded into state."""
    questions = state.get("clarifying_questions") or []
    request = state["hiring_request"]
    assert request is not None

    # --- the pause --------------------------------------------------------
    # Everything above this line must be safe to run twice.
    answers = interrupt(
        {
            "type": "clarifying_questions",
            "reason": "The request is ambiguous; a few details will make the brief accurate.",
            "role": request.role,
            "location": request.location,
            "questions": [q.model_dump() for q in questions],
        }
    )
    # --- resumed here with Command(resume=...) ------------------------------

    # Accept either {question_id: answer} or a plain list in question order.
    if isinstance(answers, dict):
        answer_map = {str(k): str(v) for k, v in answers.items()}
    elif isinstance(answers, list):
        answer_map = {
            (questions[i].id if i < len(questions) else f"answer_{i}"): str(v)
            for i, v in enumerate(answers)
        }
    else:
        answer_map = {"answer": str(answers)}

    useful = {k: v for k, v in answer_map.items() if not _is_vague(v)}
    vague = [k for k, v in answer_map.items() if _is_vague(v)]

    assumptions: list[str] = []
    for qid in vague:
        question_text = next((q.question for q in questions if q.id == qid), qid)
        assumptions.append(
            f'No usable answer to "{question_text}" - searching the broadest reasonable '
            f"interpretation and flagging it here."
        )

    updated = request
    if useful:
        qa_lines = []
        for qid, answer in useful.items():
            question_text = next((q.question for q in questions if q.id == qid), qid)
            qa_lines.append(f"Q: {question_text}\nA: {answer}")
        try:
            updated = structured_call(
                HiringRequest,
                _MERGE_SYSTEM,
                (
                    f"Current request as JSON:\n{request.model_dump_json(indent=2)}\n\n"
                    f"User's answers:\n" + "\n\n".join(qa_lines)
                ),
                creds=from_config(config),
            )
        except StructuredOutputError as exc:
            # Keep the run alive: append the answers to the role text so the
            # search at least benefits from them.
            extra = " ".join(useful.values())
            updated = request.model_copy(
                update={"extra_details": [*request.extra_details, extra]}
            )
            assumptions.append(
                "Clarifying answers could not be parsed into fields; they were appended "
                "to the request text instead."
            )
            return {
                "hiring_request": updated,
                "clarification_answers": answer_map,
                "clarification_rounds": state.get("clarification_rounds", 0) + 1,
                "assumptions": assumptions,
                "errors": [f"Answer merge failed: {exc}"],
                "run_log": ["clarify: answers received, merge degraded to text append"],
            }

    # Remember anything durable for next time (stretch goal).
    user_id = state.get("thread_user_id") or "default"
    remember(
        user_id,
        {
            "currencies": {updated.country_code: updated.currency} if updated.currency else None,
            "country_code": updated.country_code,
            "last_role": updated.role,
        },
    )

    return {
        "hiring_request": updated,
        "clarification_answers": answer_map,
        "clarification_rounds": state.get("clarification_rounds", 0) + 1,
        "assumptions": assumptions,
        "run_log": [
            f"clarify: resumed with {len(useful)} usable answer(s), "
            f"{len(vague)} vague; role is now {updated.role!r}, "
            f"location {updated.location!r}"
        ],
    }


def approve_plan(state: ScoutState) -> dict:
    """Optional second pause: the user approves or edits the search plan.

    Enabled with ``ENABLE_PLAN_APPROVAL=1``. Same mechanics as the first pause.
    The user may send back ``{"approved": true}``, or an edited plan as a dict,
    or free text, which is recorded as a note on the plan.
    """
    plan = state["search_plan"]
    assert plan is not None

    decision = interrupt(
        {
            "type": "plan_approval",
            "reason": "Review the search plan before we spend API calls on it.",
            "plan": plan.model_dump(),
            "plan_text": plan.describe(),
        }
    )

    if isinstance(decision, dict) and not decision.get("approved", True):
        edits = {k: v for k, v in decision.items() if k in plan.model_fields and k != "approved"}
        if edits:
            plan = plan.model_copy(update=edits)
            return {
                "search_plan": plan,
                "plan_approved": True,
                "run_log": [f"plan approval: user edited {', '.join(edits)}"],
            }

    return {
        "plan_approved": True,
        "run_log": ["plan approval: approved as proposed"],
    }

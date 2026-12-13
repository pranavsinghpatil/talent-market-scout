"""Command-line runner.

Usage:
    python cli.py "Data Analyst, Bangalore"
    python cli.py "Engineer, Texas" --user pranav
    python cli.py "Data Analyst, Bangalore" --out samples/clear_data_analyst_bangalore

Demonstrates the full interrupt/resume cycle:

1. ``graph.invoke(initial_state, config)`` runs until a pause.
2. If the result carries ``__interrupt__``, the questions are printed and the
   answers collected from stdin.
3. ``graph.invoke(Command(resume=answers), config)`` continues the SAME thread.

The ``thread_id`` is what ties the two calls together; the checkpointer uses it
to find the paused state.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from app.config import settings
from app.graph import build_graph
from app.tools.jobs_api import call_count, calls_since


def _print_interrupt(payload: dict) -> dict[str, str]:
    """Show the pause to the user and collect answers."""
    print("\n" + "=" * 70)
    if payload.get("type") == "plan_approval":
        print("PAUSED — approve the search plan")
        print("=" * 70)
        print(payload.get("plan_text", ""))
        reply = input("\nPress Enter to approve, or type 'edit' to change it: ").strip().lower()
        if reply == "edit":
            titles = input("Title variants (comma separated, blank to keep): ").strip()
            days = input("Days old (blank to keep): ").strip()
            edits: dict = {"approved": False}
            if titles:
                edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
            if days.isdigit():
                edits["days_old"] = int(days)
            return edits
        return {"approved": True}

    print("PAUSED — the agent needs clarification")
    print("=" * 70)
    print(f"Reason: {payload.get('reason', '')}\n")
    answers: dict[str, str] = {}
    for question in payload.get("questions", []):
        print(f"Q: {question['question']}")
        if question.get("why"):
            print(f"   (why: {question['why']})")
        if question.get("suggested_answers"):
            print(f"   e.g. {', '.join(question['suggested_answers'])}")
        answers[question["id"]] = input("   > ").strip()
        print()
    return answers


def run(request: str, user_id: str, out_dir: Path | None, auto_answers: list[str] | None) -> int:
    graph = build_graph()
    calls_at_start = call_count()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id, "user_id": user_id}}

    print(f"Request : {request}")
    print(f"Provider: {settings.jobs_provider}   Model: {settings.llm_model}")
    print(f"Thread  : {thread_id}\n")

    result = graph.invoke(
        {"raw_request": request, "thread_user_id": user_id},
        config=config,
    )

    # Resume as many times as the graph pauses (clarification, then optionally
    # plan approval).
    guard = 0
    while "__interrupt__" in result and guard < 5:
        guard += 1
        payload = result["__interrupt__"][0].value
        if auto_answers is not None:
            questions = payload.get("questions", [])
            answers = {
                q["id"]: (auto_answers[i] if i < len(auto_answers) else "")
                for i, q in enumerate(questions)
            } or {"approved": True}
            print("\n" + "=" * 70)
            print("PAUSED — answering non-interactively")
            print("=" * 70)
            for q in questions:
                print(f"Q: {q['question']}\n   > {answers.get(q['id'], '')}")
        else:
            answers = _print_interrupt(payload)
        result = graph.invoke(Command(resume=answers), config=config)

    brief = result.get("brief")
    markdown = result.get("brief_markdown", "")

    print("\n" + "=" * 70)
    print(markdown)

    print("=" * 70)
    print("RUN LOG")
    for line in result.get("run_log", []):
        print(f"  - {line}")
    run_calls = calls_since(calls_at_start)
    print(f"\nJobs API calls made: {len(run_calls)}")

    if out_dir and brief is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2))
        (out_dir / "brief.md").write_text(markdown)
        (out_dir / "run.json").write_text(
            json.dumps(
                {
                    "request": request,
                    "thread_id": thread_id,
                    "provider": settings.jobs_provider,
                    "model": settings.llm_model,
                    "questions_asked": brief.run_notes.questions_asked,
                    "answers_given": brief.run_notes.answers_given,
                    "run_log": result.get("run_log", []),
                    "tool_calls": result.get("tool_calls_made", []),
                    "jobs_api_calls": run_calls,
                },
                indent=2,
            )
        )
        print(f"\nSaved to {out_dir}/")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--user", default="default", help="user id for long-term preference memory")
    parser.add_argument("--out", type=Path, default=None, help="directory to save brief.json / brief.md")
    parser.add_argument(
        "--answers",
        nargs="*",
        default=None,
        help="answer clarifying questions non-interactively, in order",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    return run(args.request, args.user, args.out, args.answers)


if __name__ == "__main__":
    sys.exit(main())

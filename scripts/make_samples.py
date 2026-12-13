"""Regenerate the two required sample runs into ``samples/``.

    python scripts/make_samples.py

Reads whatever provider and model are configured in ``.env``, so running this
with real credentials replaces the offline placeholders with real runs. Each
sample folder gets:

    brief.json   the structured brief
    brief.md     the readable brief
    run.json     questions asked, answers given, run log, and every jobs-API call

The three scenarios are deliberately the ones the assessment names, plus a
third that exercises the broaden-and-retry loop.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from cli import run  # noqa: E402

SAMPLES = [
    # (folder, request, answers to clarifying questions in order)
    ("01_clear_data_analyst_bangalore", "Data Analyst, Bangalore", []),
    ("02_ambiguous_engineer_texas", "Engineer, Texas", ["software", "Austin"]),
    ("03_niche_role_broadens", "Quantum Computing Researcher, Pune", []),
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "samples"
    root.mkdir(exist_ok=True)

    print(f"Provider: {settings.jobs_provider} | Model: {settings.llm_model}\n")
    for folder, request, answers in SAMPLES:
        print("=" * 70)
        print(f"Generating {folder}")
        print("=" * 70)
        run(request, user_id="sample", out_dir=root / folder, auto_answers=answers)
        print()

    stub = settings.llm_model.startswith("stub:") or settings.jobs_provider == "mock"
    (root / "GENERATED_WITH.txt").write_text(
        f"jobs_provider={settings.jobs_provider}\n"
        f"llm_model={settings.llm_model}\n"
        f"offline_placeholder={'yes' if stub else 'no'}\n"
    )
    if stub:
        print(
            "NOTE: these were generated offline (stub model and/or mock jobs data).\n"
            "      Set real credentials in .env and re-run before submitting."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

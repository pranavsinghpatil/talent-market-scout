"""Pytest configuration.

Two jobs:

1. Make ``app`` importable no matter how pytest is invoked.
2. Force the offline test double and the mock jobs provider **before**
   ``app.config`` is imported, so running the suite can never hit a real API or
   spend money, even if ``.env`` holds live credentials.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# setdefault, not assignment: an explicit override on the command line still wins.
os.environ.setdefault("LLM_MODEL", "stub:offline")
os.environ.setdefault("LLM_FALLBACK_MODEL", "stub:offline")
os.environ.setdefault("JOBS_PROVIDER", "mock")

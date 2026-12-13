"""Long-term memory across runs (the stretch goal).

LangGraph distinguishes two kinds of persistence:

* the **checkpointer**, which saves the state of *one thread* so an interrupted
  run can resume -- that is what makes the Step 2 pause work;
* the **store**, which saves data *across threads* so the agent remembers a
  user between runs.

This module is the store half. It remembers the things a CSM would be annoyed
to repeat every single time: which currency to report in, their usual country,
and whether a role they have already clarified once was, say, software rather
than civil engineering.

Backed by ``InMemoryStore`` with a JSON file behind it so preferences survive a
process restart, which is what makes the behaviour visible in a demo.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from langgraph.store.memory import InMemoryStore

log = logging.getLogger(__name__)

STORE_PATH = Path(".scout_store.json")
_NAMESPACE_PREFIX = "user_prefs"

_store: InMemoryStore | None = None


def get_store() -> InMemoryStore:
    """Process-wide store, hydrated from disk on first use."""
    global _store
    if _store is None:
        _store = InMemoryStore()
        _load_from_disk(_store)
    return _store


def _namespace(user_id: str) -> tuple[str, str]:
    return (_NAMESPACE_PREFIX, user_id)


def _load_from_disk(store: InMemoryStore) -> None:
    if not STORE_PATH.exists():
        return
    try:
        data = json.loads(STORE_PATH.read_text())
        for user_id, prefs in data.items():
            store.put(_namespace(user_id), "preferences", prefs)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read %s, starting with empty memory: %s", STORE_PATH, exc)


def _save_to_disk(store: InMemoryStore) -> None:
    try:
        snapshot: dict[str, Any] = {}
        for item in store.search((_NAMESPACE_PREFIX,)):
            user_id = item.namespace[-1]
            snapshot[user_id] = item.value
        STORE_PATH.write_text(json.dumps(snapshot, indent=2, sort_keys=True))
    except OSError as exc:
        log.warning("Could not persist memory to %s: %s", STORE_PATH, exc)


def recall(user_id: str) -> dict[str, Any]:
    """Everything we remember about this user. Empty dict for a new user."""
    item = get_store().get(_namespace(user_id), "preferences")
    return dict(item.value) if item else {}


def remember(user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
    """Merge ``updates`` into this user's preferences and persist them.

    Only non-empty values are stored, so a run that could not determine a
    currency never overwrites a currency we already knew.

    ``currencies`` is merged per country rather than replaced, because a
    currency is only meaningful for the market it was learned in.
    """
    store = get_store()
    current = recall(user_id)
    clean = {k: v for k, v in updates.items() if v not in (None, "", [], {})}
    if not clean:
        return current
    nested = clean.pop("currencies", None)
    if nested:
        merged = dict(current.get("currencies") or {})
        merged.update(nested)
        current["currencies"] = merged
    current.update(clean)
    store.put(_namespace(user_id), "preferences", current)
    _save_to_disk(store)
    return current


def describe(prefs: dict[str, Any]) -> str:
    """One line for the run notes, so remembered context is always disclosed."""
    if not prefs:
        return "No stored preferences for this user (first run)."
    parts = [f"{k}={v}" for k, v in sorted(prefs.items())]
    return "Recalled from previous runs: " + ", ".join(parts)

"""Per-run credentials.

A deployed copy of this app serves every visitor from one process, so a
viewer who supplies their own API key must not have it picked up by somebody
else's run. That rules out module globals and environment variables.

Credentials therefore travel in LangGraph's ``config["configurable"]``, which:

* reaches every node, including the ones the Send API fans out in parallel,
  without any thread-local machinery of our own;
* is **not** written to the checkpointer, unlike graph state — so a key never
  lands in a saved run;
* falls back cleanly to the server's own keys from ``.env`` when a run supplies
  none.

Nothing here logs a key, and ``__repr__`` is overridden so one cannot reach a
traceback by accident.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from app.config import settings

# LangChain's keyword for the API key differs per provider.
_PROVIDER_KEY_ARG = {
    "google_genai": "google_api_key",
    "google_vertexai": "api_key",
    "openai": "api_key",
    "anthropic": "api_key",
    "groq": "api_key",
    "mistralai": "api_key",
}


@dataclass(frozen=True)
class Credentials:
    """Keys for one run. Empty fields mean "use the server's own"."""

    llm_api_key: str = ""
    llm_model: str = ""
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    _source: str = field(default="server", compare=False)

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return f"Credentials(source={self._source!r}, fields set: {self.describe()})"

    __str__ = __repr__

    # --- resolution against the server defaults ---------------------------

    @property
    def model(self) -> str:
        return self.llm_model or settings.llm_model

    @property
    def fallback_model(self) -> str:
        # A viewer's own key should not silently fall back to a model their key
        # may not cover; with a supplied key, the primary model is the only one.
        return "" if self.llm_api_key else settings.llm_fallback_model

    @property
    def app_id(self) -> str:
        return self.adzuna_app_id or settings.adzuna_app_id

    @property
    def app_key(self) -> str:
        return self.adzuna_app_key or settings.adzuna_app_key

    def model_kwargs(self, model_id: str) -> dict[str, Any]:
        """Extra kwargs for ``init_chat_model`` so the key is passed explicitly."""
        if not self.llm_api_key:
            return {}
        provider = model_id.split(":", 1)[0]
        arg = _PROVIDER_KEY_ARG.get(provider)
        return {arg: self.llm_api_key} if arg else {}

    def cache_token(self, model_id: str) -> str:
        """A stable, non-reversible tag so two keys never share a cached model."""
        if not self.llm_api_key:
            return f"{model_id}|server"
        import hashlib

        digest = hashlib.sha256(self.llm_api_key.encode()).hexdigest()[:16]
        return f"{model_id}|{digest}"

    def describe(self) -> str:
        """Which fields a run supplied. Never the values."""
        supplied = [
            name
            for name, value in (
                ("LLM key", self.llm_api_key),
                ("LLM model", self.llm_model),
                ("Adzuna id", self.adzuna_app_id),
                ("Adzuna key", self.adzuna_app_key),
            )
            if value
        ]
        return ", ".join(supplied) if supplied else "none"

    def with_model(self, model_id: str) -> Credentials:
        return replace(self, llm_model=model_id)


SERVER = Credentials()

_CONFIG_NAMESPACE = "credentials"


def to_config(creds: Credentials | None) -> dict[str, Any]:
    """Shape credentials for ``config["configurable"]``."""
    return {_CONFIG_NAMESPACE: creds} if creds else {}


def from_config(config: Any) -> Credentials:
    """Read credentials out of a LangGraph config. Server keys if absent."""
    if not config:
        return SERVER
    configurable = config.get("configurable") if isinstance(config, dict) else None
    if not configurable:
        return SERVER
    creds = configurable.get(_CONFIG_NAMESPACE)
    return creds if isinstance(creds, Credentials) else SERVER

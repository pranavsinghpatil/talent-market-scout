"""Model access and reliable structured output.

Two things matter here:

1. **Provider independence.** We build models through LangChain's
   ``init_chat_model`` with a ``"provider:model"`` string from the environment,
   so switching from Gemini to Claude to GPT is a one-line ``.env`` change and
   no code change.

2. **Structured output that does not fall over.** ``with_structured_output``
   usually works, but when it does not, it fails *loudly and at the worst
   moment* -- half way through a 10-batch analysis. ``structured_call`` retries
   the primary model, then falls back to a second, cheaper model, and only then
   raises. Callers that can tolerate a gap (batch analysis) catch the error and
   carry on with fewer postings rather than killing the run.
"""

from __future__ import annotations

import logging
import random
import re
import time
from functools import lru_cache
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from app.config import settings
from app.credentials import SERVER, Credentials
from app.stub_llm import STUB_PREFIX, is_stub
from app.stub_llm import respond as stub_respond

log = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when every model and attempt failed to produce valid output.

    ``kind`` lets a caller tell apart the three failures that need different
    responses: a quota that a different key would solve, a key that is wrong,
    and a model that simply would not produce valid output.
    """

    def __init__(self, message: str, kind: str = "invalid_output") -> None:
        super().__init__(message)
        self.kind = kind


# A rate limit is not a malformed response and must not be retried immediately.
# The Send fan-out issues several analysis calls at once, so on a free tier the
# second and third can be refused purely for arriving together -- retrying them
# without a pause just burns the remaining attempts.
_RATE_LIMIT_PATTERN = re.compile(
    r"429|rate.?limit|resource.?exhausted|quota|too many requests|overloaded",
    re.IGNORECASE,
)


_AUTH_PATTERN = re.compile(
    r"401|403|api.?key|unauthenticated|permission.?denied|invalid.?credential",
    re.IGNORECASE,
)


def _is_rate_limit(exc: Exception) -> bool:
    return bool(_RATE_LIMIT_PATTERN.search(str(exc)))


def _is_auth_failure(exc: Exception) -> bool:
    return bool(_AUTH_PATTERN.search(str(exc))) and not _is_rate_limit(exc)


def classify_text(text: str) -> str | None:
    """Classify a failure already rendered as a string.

    The graph degrades rather than raising, so by the time the interface sees a
    provider failure it is a line in the run's error list. This keeps the
    patterns in one place instead of duplicating them in the UI.
    """
    if not text:
        return None
    if _RATE_LIMIT_PATTERN.search(text):
        return "rate_limit"
    if _AUTH_PATTERN.search(text):
        return "auth"
    return None


def first_credential_problem(errors: list[str]) -> str | None:
    """"rate_limit", "auth" or None, from a run's collected errors."""
    for text in errors or []:
        kind = classify_text(text)
        if kind:
            return kind
    return None


def classify(exc: Exception) -> str:
    """"rate_limit" | "auth" | "invalid_output" — what the caller should say."""
    if isinstance(exc, StructuredOutputError):
        return exc.kind
    if _is_rate_limit(exc):
        return "rate_limit"
    if _is_auth_failure(exc):
        return "auth"
    return "invalid_output"


def using_stub(creds: Credentials | None = None) -> bool:
    """True when the offline test double is active instead of a real provider."""
    return is_stub((creds or SERVER).model)


@lru_cache(maxsize=16)
def _build_model(cache_token: str, model_id: str, api_key: str, temperature: float) -> BaseChatModel:
    """Cached model construction. Keyed on a hash of the key, never the key."""
    del cache_token  # part of the cache key only
    kwargs = Credentials(llm_api_key=api_key).model_kwargs(model_id) if api_key else {}
    return init_chat_model(model_id, temperature=temperature, **kwargs)


def get_model(
    model_id: str | None = None,
    temperature: float | None = None,
    creds: Credentials | None = None,
) -> BaseChatModel:
    """Return a chat model, built with this run's credentials."""
    creds = creds or SERVER
    target = model_id or creds.model
    if is_stub(target):
        raise StructuredOutputError(
            f"LLM_MODEL is set to {target!r} ({STUB_PREFIX}* is the offline test double, which "
            f"cannot do tool calling). Set a real provider in .env to use model-driven tool calls.",
            kind="invalid_output",
        )
    return _build_model(
        creds.cache_token(target),
        target,
        creds.llm_api_key,
        settings.llm_temperature if temperature is None else temperature,
    )


def structured_call(
    schema: type[TModel],
    system_prompt: str,
    user_prompt: str,
    *,
    allow_fallback: bool = True,
    creds: Credentials | None = None,
) -> TModel:
    """Call the LLM and get back a validated instance of ``schema``.

    Tries the primary model ``settings.structured_output_attempts`` times, then
    the fallback model once, then gives up.
    """
    creds = creds or SERVER

    # Offline test double -- see app/stub_llm.py. Never reached unless the model
    # is explicitly set to "stub:...".
    if is_stub(creds.model):
        return stub_respond(schema, system_prompt, user_prompt)  # type: ignore[return-value]

    messages = [("system", system_prompt), ("human", user_prompt)]
    attempts: list[tuple[str, int]] = [(creds.model, settings.structured_output_attempts)]
    fallback = creds.fallback_model
    if allow_fallback and fallback and fallback != creds.model:
        attempts.append((fallback, 1))

    last_error: Exception | None = None
    for model_id, tries in attempts:
        attempt = 0
        rate_limit_waits = 0
        while attempt < tries:
            attempt += 1
            try:
                model = get_model(model_id, creds=creds).with_structured_output(schema)
                result = model.invoke(messages)
                if isinstance(result, schema):
                    return result
                # Some providers hand back a dict; validate it ourselves.
                return schema.model_validate(result)
            except Exception as exc:  # noqa: BLE001 - we genuinely want everything
                last_error = exc
                if _is_rate_limit(exc) and rate_limit_waits < settings.rate_limit_max_waits:
                    # Wait and retry without consuming a malformed-output attempt.
                    delay = settings.rate_limit_base_delay_s * (2**rate_limit_waits)
                    delay += random.uniform(0, delay * 0.25)  # jitter, so parallel
                    rate_limit_waits += 1                     # batches don't resync
                    attempt -= 1
                    log.warning(
                        "rate limited (model=%s schema=%s); waiting %.1fs (%s/%s)",
                        model_id, schema.__name__, delay,
                        rate_limit_waits, settings.rate_limit_max_waits,
                    )
                    time.sleep(delay)
                    continue
                log.warning(
                    "structured_output failed (model=%s attempt=%s/%s schema=%s): %s",
                    model_id, attempt, tries, schema.__name__, exc,
                )
    kind = classify(last_error) if last_error else "invalid_output"
    raise StructuredOutputError(
        f"Could not get valid {schema.__name__} from any model. Last error: {last_error}",
        kind=kind,
    ) from last_error

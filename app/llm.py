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
from functools import lru_cache
from typing import TypeVar

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from app.config import settings
from app.stub_llm import STUB_PREFIX, is_stub
from app.stub_llm import respond as stub_respond

log = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when every model and attempt failed to produce valid output."""


def using_stub() -> bool:
    """True when the offline test double is active instead of a real provider."""
    return is_stub(settings.llm_model)


@lru_cache(maxsize=4)
def get_model(model_id: str | None = None, temperature: float | None = None) -> BaseChatModel:
    """Return a chat model. Cached so we build each configuration only once."""
    target = model_id or settings.llm_model
    if is_stub(target):
        raise StructuredOutputError(
            f"LLM_MODEL is set to {target!r} ({STUB_PREFIX}* is the offline test double, which "
            f"cannot do tool calling). Set a real provider in .env to use model-driven tool calls."
        )
    return init_chat_model(
        target,
        temperature=settings.llm_temperature if temperature is None else temperature,
    )


def structured_call(
    schema: type[TModel],
    system_prompt: str,
    user_prompt: str,
    *,
    allow_fallback: bool = True,
) -> TModel:
    """Call the LLM and get back a validated instance of ``schema``.

    Tries the primary model ``settings.structured_output_attempts`` times, then
    the fallback model once, then gives up.
    """
    # Offline test double -- see app/stub_llm.py. Never reached unless LLM_MODEL
    # is explicitly set to "stub:...".
    if is_stub(settings.llm_model):
        return stub_respond(schema, system_prompt, user_prompt)  # type: ignore[return-value]

    messages = [("system", system_prompt), ("human", user_prompt)]
    attempts: list[tuple[str, int]] = [(settings.llm_model, settings.structured_output_attempts)]
    if allow_fallback and settings.llm_fallback_model != settings.llm_model:
        attempts.append((settings.llm_fallback_model, 1))

    last_error: Exception | None = None
    for model_id, tries in attempts:
        for attempt in range(1, tries + 1):
            try:
                model = get_model(model_id).with_structured_output(schema)
                result = model.invoke(messages)
                if isinstance(result, schema):
                    return result
                # Some providers hand back a dict; validate it ourselves.
                return schema.model_validate(result)
            except Exception as exc:  # noqa: BLE001 - we genuinely want everything
                last_error = exc
                log.warning(
                    "structured_output failed (model=%s attempt=%s/%s schema=%s): %s",
                    model_id,
                    attempt,
                    tries,
                    schema.__name__,
                    exc,
                )
    raise StructuredOutputError(
        f"Could not get valid {schema.__name__} from any model. Last error: {last_error}"
    ) from last_error

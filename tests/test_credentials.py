"""Credentials must stay scoped to one run and never leak into a saved state."""

from __future__ import annotations

from app.credentials import SERVER, Credentials, from_config, to_config
from app.llm import first_credential_problem


def test_absent_config_falls_back_to_server_keys() -> None:
    assert from_config(None) is SERVER
    assert from_config({}) is SERVER
    assert from_config({"configurable": {}}) is SERVER
    assert from_config({"configurable": {"thread_id": "x"}}) is SERVER


def test_credentials_round_trip_through_config() -> None:
    creds = Credentials(llm_api_key="secret-value", llm_model="openai:gpt-4o-mini")
    config = {"configurable": {"thread_id": "t", **to_config(creds)}}
    assert from_config(config) is creds


def test_a_key_never_appears_in_repr_or_str() -> None:
    """A traceback or a log line must not be able to expose the key."""
    creds = Credentials(llm_api_key="sk-do-not-print-me", adzuna_app_key="adz-secret")
    for text in (repr(creds), str(creds), f"{creds}"):
        assert "do-not-print-me" not in text
        assert "adz-secret" not in text
    assert "LLM key" in creds.describe()
    assert "sk-do-not-print-me" not in creds.describe()


def test_two_keys_never_share_a_cached_model() -> None:
    a = Credentials(llm_api_key="key-a")
    b = Credentials(llm_api_key="key-b")
    model = "google_genai:gemini-2.0-flash"
    assert a.cache_token(model) != b.cache_token(model)
    assert SERVER.cache_token(model).endswith("|server")
    # The token must not contain the key itself.
    assert "key-a" not in a.cache_token(model)


def test_supplied_key_disables_the_server_fallback_model() -> None:
    """A viewer's key may not cover the fallback model, so do not reach for it."""
    assert Credentials(llm_api_key="theirs").fallback_model == ""
    assert SERVER.fallback_model != ""


def test_provider_specific_key_argument() -> None:
    creds = Credentials(llm_api_key="k")
    assert creds.model_kwargs("google_genai:gemini-2.0-flash") == {"google_api_key": "k"}
    assert creds.model_kwargs("openai:gpt-4o-mini") == {"api_key": "k"}
    assert creds.model_kwargs("anthropic:claude-sonnet-4-20250514") == {"api_key": "k"}
    assert SERVER.model_kwargs("openai:gpt-4o-mini") == {}


def test_run_errors_are_classified_so_the_interface_can_respond() -> None:
    assert first_credential_problem(["429 Resource exhausted for quota"]) == "rate_limit"
    assert first_credential_problem(["API key not valid. Please pass a valid API key."]) == "auth"
    assert first_credential_problem(["Batch 2/3 failed: schema mismatch"]) is None
    assert first_credential_problem([]) is None


# --- a rewording may not change the numbers ---------------------------------


def test_a_rewording_that_drops_a_figure_is_rejected() -> None:
    from app.nodes.brief import _keeps_every_figure

    computed = "Median advertised pay is INR 1,475,000 per year, from 8 of 96 postings (8%)."
    assert _keeps_every_figure(computed, "Pay sits at INR 1,475,000 across 8 of 96 postings (8%).")
    # re-rounded
    assert not _keeps_every_figure(computed, "Pay is about INR 1,500,000 from 8 of 96 (8%).")
    # dropped
    assert not _keeps_every_figure(computed, "Median advertised pay is INR 1,475,000 per year.")
    # re-rendered as a word
    assert not _keeps_every_figure("7 relevant postings are live.", "Seven postings are live.")

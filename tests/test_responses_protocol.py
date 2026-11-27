"""OpenAI Responses protocol: catalog, resolution and parameter policy."""

from __future__ import annotations

from seed_model_providers.model_providers import (
    PROVIDER_CATALOG,
    apply_chat_stream_options,
    apply_chat_thinking_extra_body,
    get_provider_spec,
    infer_provider_from_url,
    list_provider_catalog,
    normalize_provider_id,
    normalize_responses_reasoning_effort,
    resolve_chat_protocol,
)


# --- catalog ---------------------------------------------------------------

def test_catalog_has_openai_responses_provider() -> None:
    ids = {p["id"] for p in PROVIDER_CATALOG}
    assert "openai_responses" in ids


def test_openai_responses_provider_spec() -> None:
    spec = get_provider_spec("openai_responses")
    assert spec["chat_protocol"] == "openai_responses"
    assert spec["default_base_url"] == "https://api.openai.com/v1"
    assert spec["models"]["chat"]


def test_catalog_listing_exposes_openai_responses() -> None:
    ids = {p["id"] for p in list_provider_catalog()}
    assert "openai_responses" in ids


def test_existing_openai_provider_untouched() -> None:
    """The classic OpenAI provider must keep the Chat Completions protocol."""
    spec = get_provider_spec("openai")
    assert spec["chat_protocol"] == "openai"


# --- resolution ------------------------------------------------------------

def test_normalize_provider_id_accepts_openai_responses() -> None:
    assert normalize_provider_id("openai_responses") == "openai_responses"


def test_resolve_chat_protocol_by_provider() -> None:
    assert (
        resolve_chat_protocol(
            provider="openai_responses", base_url="https://api.openai.com/v1"
        )
        == "openai_responses"
    )


def test_resolve_chat_protocol_by_responses_url() -> None:
    assert (
        resolve_chat_protocol(provider="", base_url="https://gw.example.com/v1/responses")
        == "openai_responses"
    )


def test_infer_provider_from_responses_path() -> None:
    assert infer_provider_from_url("https://gw.example.com/v1/responses") == (
        "openai_responses"
    )


def test_openai_host_without_responses_path_stays_openai() -> None:
    assert (
        resolve_chat_protocol(provider="", base_url="https://api.openai.com/v1")
        == "openai"
    )


# --- reasoning effort ------------------------------------------------------

def test_responses_reasoning_effort_keeps_native_scale() -> None:
    """Responses has its own scale; xhigh must not be folded into max."""
    assert normalize_responses_reasoning_effort("xhigh") == "xhigh"
    assert normalize_responses_reasoning_effort("minimal") == "minimal"
    assert normalize_responses_reasoning_effort("none") == "none"


def test_responses_reasoning_effort_aliases() -> None:
    assert normalize_responses_reasoning_effort("max") == "xhigh"
    assert normalize_responses_reasoning_effort("off") == "none"
    assert normalize_responses_reasoning_effort("bogus") == "medium"


# --- request parameter policy ---------------------------------------------

def test_responses_thinking_uses_reasoning_object() -> None:
    params: dict = {"reasoning_effort": "high"}
    extra: dict = {}
    apply_chat_thinking_extra_body(
        chat_protocol="openai_responses",
        base_url="",
        params=params,
        extra_body=extra,
        resolved_thinking=True,
        reasoning_effort="high",
        model="gpt-5.1",
    )
    assert extra["reasoning"]["effort"] == "high"
    assert extra["reasoning"]["summary"] == "auto"
    # The flat Chat Completions key is rejected by /v1/responses.
    assert "reasoning_effort" not in params


def test_responses_strips_flat_reasoning_effort() -> None:
    params: dict = {"reasoning_effort": "low"}
    extra: dict = {}
    apply_chat_thinking_extra_body(
        chat_protocol="openai_responses",
        base_url="",
        params=params,
        extra_body=extra,
        resolved_thinking=False,
        reasoning_effort="low",
        model="gpt-5.1",
    )
    assert "reasoning_effort" not in params
    assert extra["reasoning"]["effort"] == "low"


def test_responses_does_not_send_stream_options() -> None:
    """/v1/responses rejects the Chat Completions stream_options field."""
    params: dict = {"stream": True}
    apply_chat_stream_options(chat_protocol="openai_responses", params=params)
    assert "stream_options" not in params


def test_openai_still_sends_stream_options() -> None:
    params: dict = {"stream": True}
    apply_chat_stream_options(chat_protocol="openai", params=params)
    assert params["stream_options"]["include_usage"] is True

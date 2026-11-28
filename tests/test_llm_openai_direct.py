"""OpenAI direct adapter tests with an injected httpx MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest
from app.agent.state import ClassifyDecision
from app.core.config import Settings
from app.llm.base import LLMError, Usage
from app.llm.openai_direct import OpenAIDirectProvider
from pydantic import SecretStr

SENTINEL = "sentinel-key"
MODEL = "sentinel-model"


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "openai_direct_api_key": SecretStr(SENTINEL),
        "openai_direct_model": MODEL,
        "openai_direct_base_url": "https://api.test/v1",
    }
    values.update(overrides)
    return Settings(**values)


def _provider(handler) -> OpenAIDirectProvider:
    return OpenAIDirectProvider(_settings(), transport=httpx.MockTransport(handler))


def _messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": "question"}]


async def test_success_parses_json_and_maps_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        assert body["max_completion_tokens"] == 1024
        assert request.headers["authorization"] == f"Bearer {SENTINEL}"
        assert body["messages"][-1]["role"] == "system"
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [{"message": {"content": '{"path": "data"}'}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    result = await _provider(handler).complete(_messages(), ClassifyDecision)

    assert result.parsed.path == "data"
    assert result.usage == Usage(input_tokens=11, output_tokens=7)
    assert result.model == MODEL


async def test_status_errors_are_sanitized() -> None:
    cases = ((401, "auth"), (403, "auth"), (404, "not found"), (429, "rate limit"))
    for status, code in cases:
        provider = _provider(
            lambda request, status=status: httpx.Response(status, json={"error": {}})
        )

        with pytest.raises(LLMError) as error:
            await provider.complete(_messages(), ClassifyDecision)

        assert str(error.value) == code


async def test_content_filter_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"code": "content_filter", "message": "blocked"}},
        )

    with pytest.raises(LLMError) as error:
        await _provider(handler).complete(_messages(), ClassifyDecision)

    assert str(error.value) == "content filter"


async def test_timeout_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("slow")

    with pytest.raises(LLMError) as error:
        await _provider(handler).complete(_messages(), ClassifyDecision)

    assert str(error.value) == "timeout"


async def test_bad_json_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "not json"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    with pytest.raises(LLMError) as error:
        await _provider(handler).complete(_messages(), ClassifyDecision)

    assert str(error.value) == "schema"


async def test_sentinel_key_never_appears_in_error_or_settings() -> None:
    settings = _settings()
    provider = OpenAIDirectProvider(
        settings,
        transport=httpx.MockTransport(lambda request: httpx.Response(401, json={"error": {}})),
    )

    with pytest.raises(LLMError) as error:
        await provider.complete(_messages(), ClassifyDecision)

    assert SENTINEL not in str(error.value)
    assert SENTINEL not in repr(settings)

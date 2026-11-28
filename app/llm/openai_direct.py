"""OpenAI direct provider, built on httpx only. No vendor SDK is imported.

One attempt per call, a fixed timeout and sanitized errors. The key is read
from SecretStr at call time and is never logged or returned. The module name
deliberately does not add a package called "openai" to sys.modules.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import httpx
from pydantic import BaseModel

from app.core.config import Settings
from app.llm.base import (
    Completion,
    LLMError,
    Message,
    ProviderNotConfigured,
    Usage,
)

JSON_INSTRUCTION = "Reply with one JSON object matching this JSON schema exactly:\n"


class OpenAIDirectProvider:
    """Chat Completions client for https://api.openai.com/v1."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_key = settings.openai_direct_api_key
        self._model = settings.openai_direct_model
        base_url = settings.openai_direct_base_url or "https://api.openai.com/v1"
        self._base_url = base_url.rstrip("/")
        self._max_output_tokens = settings.llm_max_output_tokens
        self._timeout_s = settings.llm_request_timeout_s
        self._transport = transport

    def _authorization(self) -> str:
        if self._api_key is None or not self._api_key.get_secret_value():
            raise ProviderNotConfigured("OPENAI_DIRECT_API_KEY is not set")
        return f"Bearer {self._api_key.get_secret_value()}"

    async def complete[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        timeout_s: float | None = None,
    ) -> Completion[T]:
        payload = {
            "model": self._model,
            "messages": [
                {"role": message["role"], "content": message["content"]} for message in messages
            ]
            + [
                {
                    "role": "system",
                    "content": JSON_INSTRUCTION
                    + json.dumps(schema.model_json_schema(), sort_keys=True),
                }
            ],
            "max_completion_tokens": self._max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": self._authorization(),
            "Content-Type": "application/json",
        }
        timeout = timeout_s if timeout_s is not None else self._timeout_s
        try:
            async with httpx.AsyncClient(transport=self._transport, timeout=timeout) as client:
                response = await client.post(
                    f"{self._base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as error:
            raise LLMError("timeout") from error
        except httpx.HTTPError as error:
            raise LLMError("server") from error
        self._raise_for_status(response)
        return self._parse(response, schema)

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        if status in (401, 403):
            raise LLMError("auth")
        if status == 404:
            raise LLMError("not found")
        if status == 429:
            raise LLMError("rate limit")
        if self._is_content_filter(response):
            raise LLMError("content filter")
        if status >= 500:
            raise LLMError("server")
        if status >= 400:
            raise LLMError("schema")

    @staticmethod
    def _is_content_filter(response: httpx.Response) -> bool:
        """Read the error code only; the body is never returned or logged."""
        try:
            body = response.json()
        except ValueError:
            return False
        error = body.get("error") if isinstance(body, dict) else None
        if not isinstance(error, dict):
            return False
        code = str(error.get("code") or "").lower()
        message = str(error.get("message") or "").lower()
        return "content_filter" in code or "content filter" in message

    def _parse[T: BaseModel](self, response: httpx.Response, schema: type[T]) -> Completion[T]:
        try:
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            usage = body["usage"]
            parsed = schema.model_validate_json(content)
            return Completion(
                parsed=parsed,
                usage=Usage(
                    input_tokens=int(usage["prompt_tokens"]),
                    output_tokens=int(usage["completion_tokens"]),
                ),
                model=str(body.get("model") or self._model),
                raw_text=content,
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise LLMError("schema") from error

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise ProviderNotConfigured("OpenAI direct embeddings are not configured")

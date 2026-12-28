"""Ollama OpenAI-compatible ModelProvider adapter with strict local-only defaults."""
from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlparse

import httpx

from .provider import (
    ERR_AUTH_ERROR,
    ERR_CONNECTION_ERROR,
    ERR_EMPTY_RESPONSE,
    ERR_HTTP_ERROR,
    ERR_NON_LOCAL_URL,
    ERR_TIMEOUT,
    ERR_TOOL_CALL_FORBIDDEN,
    ModelCallResult,
    ModelError,
)

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_base_url(base_url: str, *, allow_cloud: bool = False) -> str:
    """Validate base_url scheme and enforce loopback-only unless allow_cloud=True."""
    raw = (base_url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or not parsed.hostname:
        raise ModelError(
            f"Invalid model base URL: {base_url!r}",
            code=ERR_NON_LOCAL_URL,
            retryable=False,
        )
    if parsed.username is not None or parsed.password is not None:
        raise ModelError(
            "Credentials in model base URL are not allowed",
            code=ERR_NON_LOCAL_URL,
            retryable=False,
        )
    host = parsed.hostname.lower()
    if not allow_cloud and host not in ALLOWED_LOOPBACK_HOSTS:
        raise ModelError(
            f"Non-local model URL rejected: {host!r}",
            code=ERR_NON_LOCAL_URL,
            retryable=False,
        )
    return raw.rstrip("/")


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


class OllamaModelProvider:
    """OpenAI-compatible /chat/completions adapter for local Ollama inference.

    Enforces loopback-only endpoints by default, disables redirects, never sends
    `tools` or `tool_choice`, rejects any response containing `tool_calls` or
    `function_call`, and never reads collector environment variables.
    """

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        allow_cloud: bool = False,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.base_url = base_url
        self.allow_cloud = allow_cloud
        self._api_key = api_key
        self._client = client
        self.temperature = temperature

    def generate(
        self,
        *,
        role: str,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        model: str,
        timeout_s: int,
        max_tokens: int,
    ) -> ModelCallResult:
        normalized_base = validate_base_url(self.base_url, allow_cloud=self.allow_cloud)
        endpoint = f"{normalized_base}/chat/completions"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": f"alphacouncil_{role}",
                    "strict": True,
                    "schema": schema,
                },
            },
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        start = time.perf_counter()
        owns_client = self._client is None
        client = (
            httpx.Client(follow_redirects=False, trust_env=False)
            if owns_client
            else self._client
        )
        try:
            response = client.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=timeout_s,
                follow_redirects=False,
            )
        except httpx.TimeoutException as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            raise ModelError(
                f"Model request timed out after {timeout_s}s",
                code=ERR_TIMEOUT,
                retryable=True,
                latency_ms=latency_ms,
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError) as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            raise ModelError(
                "Failed to connect to model endpoint",
                code=ERR_CONNECTION_ERROR,
                retryable=True,
                latency_ms=latency_ms,
            ) from exc
        except httpx.HTTPError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            raise ModelError(
                "HTTP client error calling model endpoint",
                code=ERR_HTTP_ERROR,
                retryable=True,
                latency_ms=latency_ms,
            ) from exc
        finally:
            if owns_client:
                client.close()

        latency_ms = int((time.perf_counter() - start) * 1000)
        status = response.status_code

        if status in (401, 403):
            raise ModelError(
                f"Model endpoint authentication failed (HTTP {status})",
                code=ERR_AUTH_ERROR,
                retryable=False,
                latency_ms=latency_ms,
            )
        if status >= 500 or status == 429:
            raise ModelError(
                f"Model endpoint server error (HTTP {status})",
                code=ERR_HTTP_ERROR,
                retryable=True,
                latency_ms=latency_ms,
            )
        if status < 200 or status >= 300:
            raise ModelError(
                f"Model endpoint returned HTTP {status}",
                code=ERR_HTTP_ERROR,
                retryable=False,
                latency_ms=latency_ms,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ModelError(
                "Model endpoint returned non-JSON body",
                code=ERR_EMPTY_RESPONSE,
                retryable=True,
                latency_ms=latency_ms,
            ) from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ModelError(
                "Model response missing choices",
                code=ERR_EMPTY_RESPONSE,
                retryable=True,
                latency_ms=latency_ms,
            )

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            raise ModelError(
                "Model response missing message object",
                code=ERR_EMPTY_RESPONSE,
                retryable=True,
                latency_ms=latency_ms,
            )

        if message.get("tool_calls") or message.get("function_call"):
            raise ModelError(
                "Model attempted a forbidden tool or function call",
                code=ERR_TOOL_CALL_FORBIDDEN,
                retryable=False,
                latency_ms=latency_ms,
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ModelError(
                "Model returned empty message content",
                code=ERR_EMPTY_RESPONSE,
                retryable=True,
                latency_ms=latency_ms,
            )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        resp_model = data.get("model") if isinstance(data.get("model"), str) and data.get("model") else model
        return ModelCallResult(
            content=content,
            model=resp_model,
            latency_ms=latency_ms,
            input_tokens=_optional_int(usage.get("prompt_tokens")),
            output_tokens=_optional_int(usage.get("completion_tokens")),
        )

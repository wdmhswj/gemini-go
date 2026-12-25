"""OpenCode Go OpenAI-compatible provider client."""
from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any

import httpx
from openai import APIConnectionError, APIError, OpenAI, RateLimitError

from .config import Config, is_loopback_url, is_opencode_url
from .models import OPENCODE_GO_MODELS_URL
from .safety import redact_secrets

DEFAULT_READ_TIMEOUT_SECONDS = 360.0
MAX_TRANSIENT_RETRIES = 2
_PROCESS_SESSION_ID = "ses_" + uuid.uuid4().hex


class ProviderError(RuntimeError):
    """Base error for provider failures (already redacted)."""


class ProviderOutputTruncated(ProviderError):
    """Provider stopped with finish_reason == 'length'."""


class ProviderContentFiltered(ProviderError):
    """Provider stopped with finish_reason == 'content_filter'."""


class ProviderCancelled(ProviderError):
    """Request was cancelled."""


def make_session_id(conversation_id: str = "") -> str:
    """Return a deterministic OpenCode Go session affinity header."""
    seed = (
        (conversation_id or "").strip()
        or (os.getenv("ANTIGRAVITY_CONVERSATION_ID") or "").strip()
        or (os.getenv("ANTIGRAVITY_ROOT_CONVERSATION_ID") or "").strip()
        or (os.getenv("CODEX_THREAD_ID") or "").strip()
    )
    if seed:
        return "ses_" + str(uuid.uuid5(uuid.NAMESPACE_URL, "gemini-go/" + seed))
    return _PROCESS_SESSION_ID


def build_http_client(base_url: str, timeout_seconds: float) -> httpx.Client:
    timeout = httpx.Timeout(
        connect=min(15.0, max(1.0, timeout_seconds)),
        read=max(1.0, timeout_seconds),
        write=min(30.0, max(1.0, timeout_seconds)),
        pool=min(30.0, max(1.0, timeout_seconds)),
    )
    # Never route loopback test endpoints through inherited HTTP proxies.
    return httpx.Client(
        timeout=timeout,
        trust_env=not is_loopback_url(base_url),
    )


def _sleep_cancelable(seconds: float, cancel_event: threading.Event | None) -> None:
    if cancel_event is None:
        time.sleep(seconds)
        return
    if cancel_event.wait(seconds):
        raise ProviderCancelled("provider request cancelled")


def _use_streaming(base_url: str) -> bool:
    override = (os.getenv("GEMINI_GO_STREAM") or "").strip().lower()
    if override in ("0", "false", "no"):
        return False
    if override in ("1", "true", "yes"):
        return True
    # Stream SSE for remote endpoints to keep connections alive during long generations.
    return not is_loopback_url(base_url)


def _assemble_stream(stream) -> dict[str, Any]:
    """Assemble OpenAI chat completion SSE chunks into a standard completion dict."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    model = ""

    for chunk in stream:
        data = chunk.model_dump(exclude_none=True) if hasattr(chunk, "model_dump") else dict(chunk)
        if data.get("model"):
            model = str(data["model"])
        if data.get("usage"):
            usage = dict(data["usage"])
        for choice in data.get("choices") or []:
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls_map.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                if tc.get("type"):
                    slot["type"] = str(tc["type"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts),
    }
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls_map:
        message["tool_calls"] = [tool_calls_map[i] for i in sorted(tool_calls_map)]

    payload: dict[str, Any] = {
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason or "stop"}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def chat_completion(
    config: Config,
    model_id: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_output_tokens: int,
    session_id: str,
    timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Perform one OpenAI-compatible chat completion request with bounded retries."""
    if cancel_event is not None and cancel_event.is_set():
        raise ProviderCancelled("provider request cancelled")

    arguments: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_output_tokens,
    }
    if config.reasoning_effort != "provider-default":
        arguments["reasoning_effort"] = config.reasoning_effort
    if tools:
        arguments["tools"] = tools

    use_stream = _use_streaming(config.base_url)
    headers = {
        "Accept-Encoding": "identity",
        "x-opencode-session": session_id,
    }

    last_error: str = ""
    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled("provider request cancelled")
        http_client = build_http_client(config.base_url, timeout_seconds)
        client: OpenAI | None = None
        try:
            client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url,
                default_headers=headers,
                max_retries=0,
                http_client=http_client,
            )
            if use_stream:
                stream = client.chat.completions.create(
                    **arguments,
                    stream=True,
                    stream_options={"include_usage": True},
                )
                try:
                    payload = _assemble_stream(stream)
                finally:
                    close_fn = getattr(stream, "close", None)
                    if callable(close_fn):
                        close_fn()
            else:
                response = client.chat.completions.create(**arguments)
                payload = response.model_dump(exclude_none=True)
            choices = payload.get("choices") or []
            if not choices:
                raise ProviderError("provider returned empty choices")
            finish_reason = choices[0].get("finish_reason")
            if finish_reason == "length":
                raise ProviderOutputTruncated(
                    "output_truncated: provider stopped with finish_reason='length'"
                )
            if finish_reason == "content_filter":
                raise ProviderContentFiltered(
                    "content_filtered: provider stopped with finish_reason='content_filter'"
                )
            return payload
        except (ProviderOutputTruncated, ProviderContentFiltered, ProviderCancelled):
            raise
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            retryable = isinstance(exc, (APIConnectionError, RateLimitError)) or (
                isinstance(status, int) and 500 <= status < 600
            )
            summary = redact_secrets(
                f"provider API error (status={status}): {type(exc).__name__}",
                config.api_key,
            )
            last_error = summary
            if not retryable or attempt >= MAX_TRANSIENT_RETRIES:
                raise ProviderError(summary) from None
            _sleep_cancelable(min(4.0, 0.5 * (2**attempt)), cancel_event)
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                redact_secrets(f"provider client error: {type(exc).__name__}: {exc}", config.api_key)
            ) from None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            try:
                http_client.close()
            except Exception:
                pass
    raise ProviderError(last_error or "provider request failed")


def fetch_remote_models(config: Config, timeout_seconds: float = 15.0) -> list[dict[str, str]]:
    """Query OpenCode Go /models endpoint and return normalized model entries."""
    urls = [f"{config.base_url}/models"]
    if is_opencode_url(config.base_url) and OPENCODE_GO_MODELS_URL not in urls:
        urls.append(OPENCODE_GO_MODELS_URL)

    headers: dict[str, str] = {"Accept": "application/json"}
    if config.api_key and config.api_key != "local-no-auth":
        headers["Authorization"] = f"Bearer {config.api_key}"

    last_err = ""
    with build_http_client(config.base_url, timeout_seconds) as client:
        for idx, url in enumerate(urls):
            try:
                resp = client.get(url, headers=headers)
            except Exception as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}", config.api_key)
                continue
            if resp.status_code == 404 and idx + 1 < len(urls):
                continue
            if resp.status_code >= 400:
                last_err = f"HTTP {resp.status_code} from {url}"
                continue
            try:
                body = resp.json()
            except ValueError as exc:
                last_err = f"invalid JSON from {url}: {exc}"
                continue
            items = body.get("data") if isinstance(body, dict) else body
            if not isinstance(items, list):
                last_err = f"unexpected models response shape from {url}"
                continue
            normalized: list[dict[str, str]] = []
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    normalized.append(
                        {
                            "id": item["id"],
                            "owned_by": str(item.get("owned_by", "")),
                        }
                    )
            return normalized
    raise ProviderError(last_err or "failed to fetch remote models")

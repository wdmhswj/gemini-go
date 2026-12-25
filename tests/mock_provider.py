"""Reusable loopback mock OpenCode Go HTTP server for automated tests."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from unittest import mock

import httpx


ChatHandler = Callable[[dict[str, Any], dict[str, str], int], dict[str, Any]]


class MockOpenCodeGoServer:
    def __init__(
        self,
        chat_handler: ChatHandler,
        models: list[dict[str, str]] | None = None,
    ) -> None:
        self.chat_handler = chat_handler
        self.models = models or [
            {"id": "deepseek-v4.1-flash", "owned_by": "deepseek"},
            {"id": "deepseek-v4-pro", "owned_by": "deepseek"},
            {"id": "glm-5.3", "owned_by": "zhipuai"},
            {"id": "glm-5.4", "owned_by": "zhipuai"},
            {"id": "kimi-k3.2-flash", "owned_by": "moonshot"},
            {"id": "minimax-m4", "owned_by": "minimax"},
        ]
        self.requests: list[dict[str, Any]] = []
        self.model_requests: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> "MockOpenCodeGoServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                headers = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.model_requests.append({"path": self.path, **headers})
                if self.path.endswith("/models"):
                    payload = {"object": "list", "data": parent.models}
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                headers = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    idx = len(parent.requests)
                    parent.requests.append({"path": self.path, "headers": headers, "body": body})
                resp = parent.chat_handler(body, headers, idx)
                status = int(resp.pop("_status", 200)) if "_status" in resp else 200
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/openai/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def __enter__(self) -> "MockOpenCodeGoServer":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


class InMemoryOpenCodeGo:
    """In-memory httpx.MockTransport stand-in for OpenCode Go (no TCP sockets)."""

    def __init__(
        self,
        chat_handler: ChatHandler,
        models: list[dict[str, str]] | None = None,
    ) -> None:
        self.chat_handler = chat_handler
        self.models = models or [
            {"id": "deepseek-v4.1-flash", "owned_by": "deepseek"},
            {"id": "deepseek-v4-pro", "owned_by": "deepseek"},
            {"id": "glm-5.3", "owned_by": "zhipuai"},
            {"id": "glm-5.4", "owned_by": "zhipuai"},
            {"id": "kimi-k3.2-flash", "owned_by": "moonshot"},
            {"id": "minimax-m4", "owned_by": "minimax"},
        ]
        self.requests: list[dict[str, Any]] = []
        self.model_requests: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self.base_url = "http://127.0.0.1:1/openai/v1"
        self._patcher = None

    def _dispatch(self, request: httpx.Request) -> httpx.Response:
        headers = {k.lower(): v for k, v in request.headers.items()}
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            with self._lock:
                self.model_requests.append({"path": path, **headers})
            return httpx.Response(200, json={"object": "list", "data": self.models})
        if request.method == "POST" and path.endswith("/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            with self._lock:
                idx = len(self.requests)
                self.requests.append({"path": path, "headers": headers, "body": body})
            resp = dict(self.chat_handler(body, headers, idx))
            status = int(resp.pop("_status", 200)) if "_status" in resp else 200
            return httpx.Response(status, json=resp)
        return httpx.Response(404, json={"error": f"unhandled mock route: {request.method} {path}"})

    def _build_client(self, base_url: str, timeout_seconds: float) -> httpx.Client:
        transport = httpx.MockTransport(self._dispatch)
        return httpx.Client(transport=transport, timeout=max(1.0, timeout_seconds), trust_env=False)

    def __enter__(self) -> "InMemoryOpenCodeGo":
        self._patcher = mock.patch("gemini_go_mcp.provider.build_http_client", side_effect=self._build_client)
        self._patcher.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._patcher is not None:
            self._patcher.stop()
            self._patcher = None


def make_text_response(
    model: str,
    content: str,
    *,
    finish_reason: str = "stop",
    prompt_tokens: int = 100,
    completion_tokens: int = 30,
    cache_hit_tokens: int = 0,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cache_hit_tokens:
        usage["cache_hit_tokens"] = cache_hit_tokens
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


def make_tool_response(
    model: str,
    calls: list[tuple[str, str, dict[str, Any]]],
    *,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for cid, name, args in calls
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }

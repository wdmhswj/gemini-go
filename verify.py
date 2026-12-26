#!/usr/bin/env python3
"""Verifier for gemini-go Antigravity MCP server.

Modes:
  default : offline stdio handshake + list_tools + ping + list_opencode_go_models
  --mock  : offline E2E test against a loopback mock OpenCode Go server
  --live  : one bounded live Write task against OpenCode Go (requires OPENCODE_GO_API_KEY)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED_TOOLS = frozenset(
    {
        "ping",
        "list_opencode_go_models",
        "delegate_with_contract",
        "delegate_readonly_with_contract",
        "start_delegation_with_contract",
        "get_delegation_status",
        "send_delegation_message",
        "cancel_delegation",
        "get_delegation_result",
        "execute_dag_with_contract",
        "start_dag_with_contract",
        "wait_for_dag",
        "get_dag_status",
        "get_dag_result",
        "get_mutation_recovery",
        "acknowledge_mutations",
    }
)


def _load_server_entry(
    workspace: Path,
    scope: str,
    mode: str,
    global_plugins_dir: Path | None,
) -> dict:
    if mode == "plugin":
        if scope == "global":
            root = global_plugins_dir or (Path.home() / ".gemini" / "config" / "plugins")
            pdir = root / "gemini-go"
        else:
            pdir = workspace / ".agents" / "plugins" / "gemini-go"
        for rel in ("plugin.json", "rules/AGENTS.md", "skills/opencode-go-delegation/SKILL.md"):
            assert (pdir / rel).is_file(), f"missing plugin file: {pdir / rel}"
        mcp_file = pdir / "mcp_config.json"
    else:
        mcp_file = workspace / ".agents" / "mcp_config.json"

    assert mcp_file.is_file(), f"missing {mcp_file}"
    data = json.loads(mcp_file.read_text(encoding="utf-8"))
    entry = data["mcpServers"]["gemini-go"]
    assert Path(entry["command"]).is_file(), f"missing command executable: {entry['command']}"
    return entry


def _read_windows_user_env(name: str) -> str:
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            value, _reg_type = winreg.QueryValueEx(key, name)
    except OSError:
        return ""
    return value.strip() if isinstance(value, str) else ""


def _extract_text(result) -> str:
    parts = []
    for item in result.content:
        if hasattr(item, "text"):
            parts.append(item.text)
    return "\n".join(parts)


class _MockVerifyState:
    def __init__(self, target_name: str, expected_text: str) -> None:
        self.target_name = target_name
        self.expected_text = expected_text
        self.calls: list[dict] = []
        self.lock = threading.Lock()


def _start_mock_server(state: _MockVerifyState) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with state.lock:
                state.calls.append(
                    {
                        "path": self.path,
                        "model": body.get("model"),
                        "x-opencode-session": self.headers.get("x-opencode-session", ""),
                        "has_tool_role": any(m.get("role") == "tool" for m in body.get("messages", [])),
                    }
                )
            model = body.get("model", "")
            messages = body.get("messages", [])
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            user_text = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")

            if not has_tool_result:
                if "VERDICT: PASS" in user_text:
                    msg = {
                        "role": "assistant",
                        "content": "VERDICT: PASS\n- Mock supervisor verified all DAG nodes.",
                    }
                    finish_reason = "stop"
                elif "# Node task (dag_a)" in user_text:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_dag_a",
                                "type": "function",
                                "function": {
                                    "name": "Write",
                                    "arguments": json.dumps(
                                        {"path": f"a_{state.target_name}", "content": "partA"}
                                    ),
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
                elif "# Node task (dag_b)" in user_text:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_dag_b",
                                "type": "function",
                                "function": {
                                    "name": "Write",
                                    "arguments": json.dumps(
                                        {"path": f"b_{state.target_name}", "content": "partB"}
                                    ),
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
                elif model == "glm-5.3":
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_read_1",
                                "type": "function",
                                "function": {
                                    "name": "Read",
                                    "arguments": json.dumps({"path": state.target_name}),
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
                else:
                    msg = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_write_1",
                                "type": "function",
                                "function": {
                                    "name": "Write",
                                    "arguments": json.dumps(
                                        {"path": state.target_name, "content": state.expected_text}
                                    ),
                                },
                            }
                        ],
                    }
                    finish_reason = "tool_calls"
            else:
                msg = {
                    "role": "assistant",
                    "content": f"Completed mock task for {state.target_name} using {model}.",
                }
                finish_reason = "stop"

            resp = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}/openai/v1"


async def run_verify(args: argparse.Namespace) -> bool:
    workspace = args.workspace.resolve()
    entry = _load_server_entry(workspace, args.scope, args.mode, args.global_plugins_dir)
    env = {**os.environ, **(entry.get("env") or {})}
    if args.config_path is not None:
        env["GEMINI_GO_CONFIG_PATH"] = str(args.config_path.resolve())

    if args.mock:
        target_name = f"gemini_go_mock_{secrets.token_hex(4)}.txt"
        target_path = workspace / target_name
        expected_text = str(secrets.randbelow(9000) + 1000)
        state = _MockVerifyState(target_name, expected_text)
        server, thread, mock_url = _start_mock_server(state)
        tmp_dir = tempfile.TemporaryDirectory(prefix="gemini-go-verify-")
        try:
            mock_cfg = Path(tmp_dir.name) / "config.json"
            mock_cfg.write_text(
                json.dumps(
                    {
                        "base_url": mock_url,
                        "default_model": "deepseek-flash",
                        "allow_direct_model_ids": True,
                    }
                ),
                encoding="utf-8",
            )
            env["GEMINI_GO_CONFIG_PATH"] = str(mock_cfg)
            env["GEMINI_GO_STATE_DIR"] = tmp_dir.name
            params = StdioServerParameters(command=entry["command"], args=entry.get("args", []), cwd=str(workspace), env=env)
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    tool_names = {t.name for t in (await client.list_tools()).tools}
                    assert EXPECTED_TOOLS.issubset(tool_names), f"missing tools: {EXPECTED_TOOLS - tool_names}"

                    # 1. Write via deepseek-flash
                    w_res = await client.call_tool(
                        "delegate_with_contract",
                        {
                            "model": "deepseek-flash",
                            "task": f"Write {expected_text} to {target_name}.",
                            "conversation_id": "verify-mock-conv",
                            "contract": {
                                "version": 1,
                                "intent": "implement",
                                "permissions": {
                                    "tools": ["Write"],
                                    "read_paths": [target_name],
                                    "write_paths": [target_name],
                                },
                            },
                        },
                    )
                    w_text = _extract_text(w_res)
                    assert not w_res.isError and target_path.is_file(), f"mock write failed: {w_text}"
                    assert target_path.read_text(encoding="utf-8") == expected_text

                    # 2. Read via glm
                    r_res = await client.call_tool(
                        "delegate_readonly_with_contract",
                        {
                            "model": "glm",
                            "task": f"Read {target_name}.",
                            "conversation_id": "verify-mock-conv",
                            "contract": {
                                "version": 1,
                                "intent": "review",
                                "permissions": {
                                    "tools": ["Read"],
                                    "read_paths": [target_name],
                                    "write_paths": [],
                                },
                            },
                        },
                    )
                    r_text = _extract_text(r_res)
                    assert not r_res.isError and "glm-5.3" in r_text, f"mock read failed: {r_text}"

                    # 3. Verify headers & model routing for single delegations
                    models_seen = [c["model"] for c in state.calls]
                    sessions_seen = {c["x-opencode-session"] for c in state.calls}
                    assert "deepseek-v4.1-flash" in models_seen, f"missing deepseek model: {models_seen}"
                    assert "glm-5.3" in models_seen, f"missing glm-5.3 model: {models_seen}"
                    assert len(sessions_seen) == 1 and next(iter(sessions_seen)).startswith("ses_")

                    # 4. Parallel DAG + Supervisor smoke check
                    dag_a_name = f"a_{target_name}"
                    dag_b_name = f"b_{target_name}"
                    dag_res = await client.call_tool(
                        "execute_dag_with_contract",
                        {
                            "conversation_id": "verify-mock-dag",
                            "dag": {
                                "version": 1,
                                "goal": "Create two disjoint files in parallel and review",
                                "max_concurrency": 2,
                                "nodes": [
                                    {
                                        "id": "dag_a",
                                        "task": f"Create {dag_a_name}",
                                        "contract": {
                                            "version": 1,
                                            "intent": "implement",
                                            "permissions": {
                                                "tools": ["Write"],
                                                "read_paths": [dag_a_name],
                                                "write_paths": [dag_a_name],
                                            },
                                        },
                                    },
                                    {
                                        "id": "dag_b",
                                        "task": f"Create {dag_b_name}",
                                        "contract": {
                                            "version": 1,
                                            "intent": "implement",
                                            "permissions": {
                                                "tools": ["Write"],
                                                "read_paths": [dag_b_name],
                                                "write_paths": [dag_b_name],
                                            },
                                        },
                                    },
                                ],
                                "supervisor": {
                                    "enabled": True,
                                    "model": "deepseek-flash",
                                    "auto_fix_rounds": 0,
                                },
                            },
                        },
                    )
                    dag_text = _extract_text(dag_res)
                    assert not dag_res.isError and "VERDICT: PASS" in dag_text, f"mock DAG failed: {dag_text}"
                    assert (workspace / dag_a_name).read_text(encoding="utf-8") == "partA"
                    assert (workspace / dag_b_name).read_text(encoding="utf-8") == "partB"

                    # 5. Recovery & ack round-trip
                    rec = json.loads(_extract_text(await client.call_tool("get_mutation_recovery", {})))
                    assert rec["ok"] and rec["count"] >= 3
                    tids = [item["transaction_id"] for item in rec["pending"]]
                    ack = json.loads(
                        _extract_text(await client.call_tool("acknowledge_mutations", {"transaction_ids": tids}))
                    )
                    assert ack["ok"] and set(tids).issubset(set(ack["acknowledged"]))
                    print(f"PASS mock verify: {len(tool_names)} tools, models={sorted(set(models_seen))}, dag_ok=True")
                    return True
        finally:
            for extra_name in (target_name, f"a_{target_name}", f"b_{target_name}"):
                p = workspace / extra_name
                if p.exists():
                    p.unlink()
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            tmp_dir.cleanup()

    live_key = ""
    if args.live:
        live_key = (
            os.getenv("OPENCODE_GO_API_KEY")
            or _read_windows_user_env("OPENCODE_GO_API_KEY")
            or ""
        ).strip()
        if not live_key:
            print("BLOCKED: OPENCODE_GO_API_KEY is not set")
            return False
        env["OPENCODE_GO_API_KEY"] = live_key

    params = StdioServerParameters(command=entry["command"], args=entry.get("args", []), cwd=str(workspace), env=env)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            tool_names = {t.name for t in (await client.list_tools()).tools}
            assert EXPECTED_TOOLS.issubset(tool_names), f"missing tools: {EXPECTED_TOOLS - tool_names}"
            ping_out = _extract_text(await client.call_tool("ping", {}))
            assert "pong from gemini-go-mcp" in ping_out, f"unexpected ping: {ping_out}"
            models_out = json.loads(_extract_text(await client.call_tool("list_opencode_go_models", {"refresh_remote": False})))
            assert models_out.get("ok"), f"list_opencode_go_models failed: {models_out}"
            print(f"OK handshake + list_tools ({len(tool_names)} tools) + ping + models ({len(models_out['profiles'])} profiles)")

            if not args.live:
                return True

            a, b = secrets.randbelow(90) + 10, secrets.randbelow(90) + 10
            name = f"gemini_go_live_{secrets.token_hex(4)}.txt"
            target = workspace / name
            assert not target.exists()
            try:
                res = await client.call_tool(
                    "delegate_with_contract",
                    {
                        "model": args.model,
                        "workspace": str(workspace),
                        "task": f"Use Write to create {name} containing only the decimal result of {a} * {b}. Then stop.",
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {
                                "tools": ["Write"],
                                "read_paths": [name],
                                "write_paths": [name],
                            },
                        },
                    },
                )
                text = _extract_text(res).replace(live_key, "[redacted]")
                if res.isError or not target.is_file():
                    print("FAIL", text[:500])
                    return False
                ok = target.read_text(encoding="utf-8").strip() == str(a * b)
                print("PASS" if ok else "FAIL", f"model={args.model}", f"{a}*{b}={a * b}")
                return ok
            finally:
                if target.exists():
                    target.unlink()
                try:
                    rec = json.loads(
                        _extract_text(await client.call_tool("get_mutation_recovery", {"workspace": str(workspace)}))
                    )
                    tids = [
                        item["transaction_id"]
                        for item in rec.get("pending", [])
                        if item.get("path") == name
                    ]
                    if tids:
                        await client.call_tool(
                            "acknowledge_mutations",
                            {"transaction_ids": tids, "workspace": str(workspace)},
                        )
                except Exception:
                    pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--scope", choices=("workspace", "global"), default="workspace")
    ap.add_argument("--mode", choices=("plugin", "standalone"), default="plugin")
    ap.add_argument("--mock", action="store_true", help="run offline mock OpenCode Go E2E verification")
    ap.add_argument("--live", action="store_true", help="run live OpenCode Go Write verification")
    ap.add_argument("--model", default="deepseek-flash", help="model profile/ID for --live")
    ap.add_argument("--config-path", type=Path, default=None)
    ap.add_argument("--global-plugins-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.mock and args.live:
        print("ERROR: choose at most one of --mock or --live")
        return 2
    return 0 if asyncio.run(asyncio.wait_for(run_verify(args), 240)) else 1


if __name__ == "__main__":
    raise SystemExit(main())

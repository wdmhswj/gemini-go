from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mock_provider import MockOpenCodeGoServer, make_text_response, make_tool_response

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TOOLS = {
    "ping",
    "list_opencode_go_models",
    "delegate_with_contract",
    "delegate_readonly_with_contract",
    "start_delegation_with_contract",
    "get_delegation_status",
    "send_delegation_message",
    "cancel_delegation",
    "get_delegation_result",
    "get_mutation_recovery",
    "acknowledge_mutations",
}


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


def _server_exe() -> str:
    base = Path(sys.executable).parent
    for name in ("gemini-go-mcp.exe", "gemini-go-mcp.cmd", "gemini-go-mcp"):
        if (base / name).is_file():
            return str(base / name)
    raise AssertionError(f"gemini-go-mcp executable not found beside {sys.executable}")


def test_mcp_stdio_end_to_end(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    cfg_file = tmp_path / "config.json"

    def handler(body, headers, idx):
        model = body["model"]
        has_tool = any(m.get("role") == "tool" for m in body["messages"])
        if not has_tool:
            if model == "deepseek-v4.1-flash":
                return make_tool_response(model, [("w1", "Write", {"path": "ds.txt", "content": "from-deepseek"})])
            if model == "minimax-m4":
                return make_tool_response(model, [("w2", "Write", {"path": "mm.txt", "content": "from-minimax"})])
            if model in ("glm-5.3", "kimi-k3.2-flash"):
                return make_tool_response(model, [("r1", "Read", {"path": "ds.txt"})])
        return make_text_response(model, f"done:{model}")

    async def scenario():
        with MockOpenCodeGoServer(handler) as srv:
            cfg_file.write_text(
                json.dumps({"base_url": srv.base_url, "default_model": "deepseek-flash"}),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "GEMINI_GO_CONFIG_PATH": str(cfg_file),
                "GEMINI_GO_STATE_DIR": str(state_dir),
                "GEMINI_GO_WORKSPACE": str(ws),
            }
            params = StdioServerParameters(command=_server_exe(), cwd=str(ws), env=env)
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as client:
                    await client.initialize()
                    tools = {t.name for t in (await client.list_tools()).tools}
                    assert EXPECTED_TOOLS.issubset(tools)

                    ping = _text(await client.call_tool("ping", {}))
                    assert "pong from gemini-go-mcp" in ping

                    models = json.loads(_text(await client.call_tool("list_opencode_go_models", {"refresh_remote": True})))
                    assert models["ok"] and len(models["remote_models"]) == 6

                    # Write via deepseek-flash
                    r_ds = _text(
                        await client.call_tool(
                            "delegate_with_contract",
                            {
                                "model": "deepseek-flash",
                                "conversation_id": "conv-abc",
                                "task": "Create ds.txt",
                                "contract": {
                                    "version": 1,
                                    "intent": "implement",
                                    "permissions": {"tools": ["Write"], "read_paths": ["ds.txt"], "write_paths": ["ds.txt"]},
                                },
                            },
                        )
                    )
                    assert "[gemini-go handoff]" in r_ds
                    assert (ws / "ds.txt").read_text(encoding="utf-8") == "from-deepseek"

                    # Read via glm & kimi
                    for alias, provider_id in (("glm", "glm-5.3"), ("kimi", "kimi-k3.2-flash")):
                        ro = _text(
                            await client.call_tool(
                                "delegate_readonly_with_contract",
                                {
                                    "model": alias,
                                    "conversation_id": "conv-abc",
                                    "task": "Read ds.txt",
                                    "contract": {
                                        "version": 1,
                                        "intent": "review",
                                        "permissions": {"tools": ["Read"], "read_paths": ["ds.txt"], "write_paths": []},
                                    },
                                },
                            )
                        )
                        assert f"done:{provider_id}" in ro

                    # Readonly rejects write contract
                    bad_ro = _text(
                        await client.call_tool(
                            "delegate_readonly_with_contract",
                            {
                                "model": "glm",
                                "task": "Nope",
                                "contract": {
                                    "version": 1,
                                    "intent": "review",
                                    "permissions": {"tools": ["Read"], "read_paths": ["ds.txt"], "write_paths": ["ds.txt"]},
                                },
                            },
                        )
                    )
                    assert bad_ro.startswith("ERROR:")

                    # Background job via minimax
                    bg = json.loads(
                        _text(
                            await client.call_tool(
                                "start_delegation_with_contract",
                                {
                                    "model": "minimax",
                                    "task": "Create mm.txt",
                                    "contract": {
                                        "version": 1,
                                        "intent": "implement",
                                        "permissions": {"tools": ["Write"], "read_paths": ["mm.txt"], "write_paths": ["mm.txt"]},
                                    },
                                },
                            )
                        )
                    )
                    assert bg["ok"]
                    jid = bg["job_id"]
                    deadline = time.time() + 10
                    while time.time() < deadline:
                        st = json.loads(_text(await client.call_tool("get_delegation_status", {"job_id": jid})))
                        if st["ready"]:
                            break
                        await asyncio.sleep(0.05)
                    res_bg = json.loads(_text(await client.call_tool("get_delegation_result", {"job_id": jid})))
                    assert res_bg["status"] == "completed"
                    assert (ws / "mm.txt").read_text(encoding="utf-8") == "from-minimax"

                    # Recovery & acknowledge
                    rec = json.loads(_text(await client.call_tool("get_mutation_recovery", {})))
                    assert rec["ok"] and rec["count"] == 2
                    tids = [item["transaction_id"] for item in rec["pending"]]
                    ack = json.loads(_text(await client.call_tool("acknowledge_mutations", {"transaction_ids": tids})))
                    assert ack["ok"] and set(tids) == set(ack["acknowledged"]) and ack["pending"] == []

                    # Check deterministic x-opencode-session for conv-abc requests
                    conv_sessions = {
                        r["headers"]["x-opencode-session"]
                        for r in srv.requests
                        if r["body"]["model"] in ("deepseek-v4.1-flash", "glm-5.3", "kimi-k3.2-flash")
                    }
                    assert len(conv_sessions) == 1 and next(iter(conv_sessions)).startswith("ses_")

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_deploy_and_verify_mock_cli(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    cfg = tmp_path / "cfg" / "config.json"

    for cmd in (
        [sys.executable, str(ROOT / "deploy.py"), "install", "--workspace", str(ws), "--state-root", str(state), "--config-path", str(cfg)],
        [sys.executable, str(ROOT / "deploy.py"), "check", "--workspace", str(ws), "--state-root", str(state), "--config-path", str(cfg)],
        [sys.executable, str(ROOT / "verify.py"), "--workspace", str(ws), "--mock", "--config-path", str(cfg)],
        [sys.executable, str(ROOT / "deploy.py"), "uninstall", "--workspace", str(ws), "--state-root", str(state), "--config-path", str(cfg)],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"cmd failed: {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

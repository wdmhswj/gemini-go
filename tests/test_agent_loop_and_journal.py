from __future__ import annotations

import time
from pathlib import Path

import pytest

from gemini_go_mcp.agent_loop import AgentIncompleteResponse, _compute_output_cap, run_agent
from gemini_go_mcp.config import Config
from gemini_go_mcp.contract import compile_policy
from gemini_go_mcp.job_manager import DelegationJobManager
from gemini_go_mcp.journal import MutationJournal
from gemini_go_mcp.models import resolve_model
from gemini_go_mcp.provider import ProviderOutputTruncated

from mock_provider import InMemoryOpenCodeGo, make_text_response, make_tool_response


def test_dynamic_output_cap_and_budget_error():
    assert _compute_output_cap(
        context_window=10_000,
        max_output_tokens=65_536,
        used_tokens=0,
        last_prompt_tokens=0,
        last_request_bytes=0,
        request_bytes=4000,
    ) == 9_000
    with pytest.raises(Exception, match="insufficient"):
        _compute_output_cap(
            context_window=2_000,
            max_output_tokens=65_536,
            used_tokens=0,
            last_prompt_tokens=1500,
            last_request_bytes=4000,
            request_bytes=4000,
        )


def test_agent_loop_read_edit_and_journal_readback(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "hello.py"
    target.write_text("value = 1\n", encoding="utf-8")

    def handler(body, headers, idx):
        assert headers.get("x-opencode-session") == "ses_unit_123"
        if idx == 0:
            resp = make_tool_response(body["model"], [("c1", "Read", {"path": "hello.py"})])
            resp["choices"][0]["message"]["reasoning_content"] = "check file first"
            return resp
        if idx == 1:
            assert any(
                m.get("role") == "assistant" and m.get("reasoning_content") == "check file first"
                for m in body["messages"]
            )
            return make_tool_response(
                body["model"],
                [("c2", "Edit", {"path": "hello.py", "old_string": "value = 1", "new_string": "value = 42"})],
            )
        return make_text_response(body["model"], "Updated hello.py to 42.")

    with InMemoryOpenCodeGo(handler) as mock_srv:
        cfg = Config(base_url=mock_srv.base_url, api_key="local-no-auth", workspace=ws, max_output_tokens=8192)
        policy = compile_policy(
            {"permissions": {"tools": ["Read", "Edit"], "read_paths": ["hello.py"], "write_paths": ["hello.py"]}},
            readonly=False,
            workspace=ws,
        )
        journal = MutationJournal(tmp_path / "state")
        res = run_agent(
            "Change value to 42",
            cfg,
            policy,
            resolve_model("glm"),
            session_id="ses_unit_123",
            journal=journal,
        )
        assert mock_srv.requests[0]["body"]["model"] == "glm-5.3"
        assert mock_srv.requests[0]["body"]["max_tokens"] <= 8192
        assert target.read_text(encoding="utf-8") == "value = 42\n"
        assert res["workspace_evidence"][0]["readback"] == "matched"
        assert res["turns_used"] == 3
        assert res["tool_calls"] == 2

        pending = journal.query(ws)
        assert len(pending) == 1
        assert pending[0]["readback_state"] == "committed_verified"

        # Simulate external change after commit
        target.write_text("value = 99\n", encoding="utf-8")
        assert journal.query(ws)[0]["readback_state"] == "modified_externally"

        removed, remaining = journal.acknowledge(ws, [pending[0]["transaction_id"]])
        assert removed == [pending[0]["transaction_id"]]
        assert remaining == []


def test_agent_loop_truncation_and_empty_final_retry(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    policy = compile_policy({"permissions": {"tools": ["Read"], "read_paths": ["**/*"]}}, readonly=True, workspace=ws)

    # Truncation
    with InMemoryOpenCodeGo(lambda b, h, i: make_text_response(b["model"], "cut", finish_reason="length")) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        with pytest.raises(ProviderOutputTruncated, match="output_truncated"):
            run_agent("hi", cfg, policy, resolve_model("deepseek-flash"), session_id="ses_t")

    # Empty final retried once, then succeeds
    with InMemoryOpenCodeGo(
        lambda b, h, i: make_text_response(b["model"], "" if i == 0 else "recovered")
    ) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        res = run_agent("hi", cfg, policy, resolve_model("deepseek-flash"), session_id="ses_e")
        assert res["final_message"] == "recovered"
        assert res["turns_used"] == 2

    # Always empty fails
    with InMemoryOpenCodeGo(lambda b, h, i: make_text_response(b["model"], "")) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        with pytest.raises(AgentIncompleteResponse):
            run_agent("hi", cfg, policy, resolve_model("deepseek-flash"), session_id="ses_e2")


def test_background_job_manager_steering(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    seen_user_msgs: list[str] = []

    def handler(body, headers, idx):
        seen_user_msgs.extend(m.get("content", "") for m in body["messages"] if m.get("role") == "user")
        if idx == 0:
            time.sleep(0.15)
            return make_tool_response(body["model"], [("c1", "Glob", {"pattern": "*.py"})])
        return make_text_response(body["model"], "done with steering")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        policy = compile_policy({"permissions": {"tools": ["Glob"], "read_paths": ["**/*"]}}, readonly=True, workspace=ws)
        mgr = DelegationJobManager()
        started = mgr.start("scan", cfg, policy, resolve_model("kimi"), session_id="ses_job")
        jid = started["job_id"]
        assert mgr.send_message(jid, "prioritize src/")["queued"] == 1
        deadline = time.time() + 5
        while time.time() < deadline:
            st = mgr.status(jid)
            if st["ready"]:
                break
            time.sleep(0.05)
        result = mgr.result(jid)
        assert result["status"] == "completed"
        assert result["result"]["model"]["provider_model"] == "kimi-k3.2-flash"
        assert any("prioritize src/" in m for m in seen_user_msgs)


def test_sse_stream_assembly():
    from gemini_go_mcp.provider import _assemble_stream

    chunks = [
        {"model": "deepseek-v4.1-flash", "choices": [{"delta": {"reasoning_content": "think "}}]},
        {"choices": [{"delta": {"reasoning_content": "more", "content": "ok"}}]},
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "Re", "arguments": '{"pa'}}
                        ]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"name": "ad", "arguments": 'th":"a.py"}'}}]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 40, "total_tokens": 540}},
    ]
    assembled = _assemble_stream(chunks)
    assert assembled["model"] == "deepseek-v4.1-flash"
    msg = assembled["choices"][0]["message"]
    assert msg["reasoning_content"] == "think more"
    assert msg["content"] == "ok"
    assert msg["tool_calls"][0]["id"] == "call_1"
    assert msg["tool_calls"][0]["function"] == {"name": "Read", "arguments": '{"path":"a.py"}'}
    assert assembled["choices"][0]["finish_reason"] == "tool_calls"
    assert assembled["usage"]["total_tokens"] == 540

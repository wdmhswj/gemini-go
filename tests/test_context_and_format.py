from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import pytest
from pydantic import ValidationError

from gemini_go_mcp.contract import compile_policy
from gemini_go_mcp.result_format import format_sync_result
from gemini_go_mcp.task_context import ContextError, TaskContext, render_context


def _make_policy(tmp_path: Path, **overrides):
    perms = {
        "tools": ["Read"],
        "read_paths": ["demo.context.json"],
        "write_paths": [],
        **overrides,
    }
    return compile_policy({"permissions": perms}, readonly=False, workspace=tmp_path)


def test_task_context_selection_and_refresh(tmp_path: Path):
    fact = tmp_path / "demo.context.json"
    fact.write_text('{"api":"add(a,b)","unused":"skip"}', encoding="utf-8")
    policy = _make_policy(tmp_path)
    ctx = TaskContext(keys=["api", "api"], delta="only check return type")
    rendered = render_context(ctx, policy, tmp_path)
    assert json.loads(rendered) == {"delta": "only check return type", "project_facts": {"api": "add(a,b)"}}

    fact.write_text('{"api":"add(x,y)->int"}', encoding="utf-8")
    assert "add(x,y)->int" in render_context(ctx, policy, tmp_path)


def test_task_context_scope_and_validation(tmp_path: Path):
    fact = tmp_path / "demo.context.json"
    fact.write_text('{"api":"ok"}', encoding="utf-8")
    ctx = TaskContext(keys=["api"])

    for bad_perms in [
        {"read_paths": ["**/*.context.json"]},
        {"tools": ["Glob"]},
        {"deny_paths": ["demo.context.json"]},
        {"write_paths": ["demo.context.json"]},
        {"read_paths": ["demo.context.json", "other.context.json"]},
    ]:
        with pytest.raises(ContextError):
            render_context(ctx, _make_policy(tmp_path, **bad_perms), tmp_path)

    policy = _make_policy(tmp_path)
    for bad_content in [
        "{}",
        '{"api": 123}',
        '{"api": "a", "api": "b"}',
        "not json",
        "x" * 65537,
    ]:
        fact.write_text(bad_content, encoding="utf-8")
        with pytest.raises(ContextError):
            render_context(ctx, policy, tmp_path)

    with pytest.raises(ValidationError):
        TaskContext(unknown="x")
    with pytest.raises(ContextError):
        render_context(TaskContext(), policy, tmp_path)
    with pytest.raises(ContextError):
        render_context(TaskContext(goal="a" * 4096), policy, tmp_path)


def test_compact_vs_full_format():
    base = {
        "final_message": "Updated module cleanly. " * 6,
        "model": {"profile": "deepseek-flash", "provider_model": "deepseek-v4.1-flash"},
        "session_id": "ses_demo",
        "turns_used": 2,
        "tool_calls": 1,
        "tokens": {"prompt": 1000, "completion": 200, "total": 1200, "cache_hit": 500},
        "duration_seconds": 1.2,
        "mutation_bytes_reserved": 120,
        "workspace_evidence": [{"path": "a.py", "status": "committed", "readback": "matched", "warning": ""}],
        "task_contract": {"max_tool_calls": 5, "max_mutation_bytes": 1000},
        "policy_violations": [],
    }
    with mock.patch.dict(os.environ, {"GEMINI_GO_COMPACT": "0"}):
        full = format_sync_result(base)
    with mock.patch.dict(os.environ, {"GEMINI_GO_COMPACT": "1"}):
        compact = format_sync_result(base)
        fallback_calls = format_sync_result({**base, "tool_calls": 9})
        fallback_missing = format_sync_result({**base, "workspace_evidence": None})
        fallback_warn = format_sync_result(
            {**base, "workspace_evidence": [{"path": "a.py", "status": "committed", "readback": "mismatch", "warning": "bad"}]}
        )

    assert "[gemini-go handoff]" in full
    assert "[gemini-go compact]" in compact
    assert "[gemini-go handoff]" not in compact
    assert "in=1000, out=200, cache hit 50%" in compact
    assert '"model":' not in compact.split("[gemini-go compact] ", 1)[1]
    assert len(compact) < len(full)
    assert "[gemini-go handoff]" in fallback_calls
    assert "[gemini-go handoff]" in fallback_missing
    assert "[gemini-go handoff]" in fallback_warn

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from gemini_go_mcp.config import Config
from gemini_go_mcp.dag import (
    _sanitized_verify_env,
    compile_dag,
    run_dag,
    validate_verify_command,
)
from gemini_go_mcp.job_manager import DelegationJobManager, JobBusy, WorkspaceWriteLockTable
from gemini_go_mcp.journal import MutationJournal
from gemini_go_mcp.result_format import format_dag_result
from gemini_go_mcp.safety import pattern_sets_overlap, patterns_may_overlap

from mock_provider import InMemoryOpenCodeGo, make_text_response, make_tool_response


def test_patterns_may_overlap_and_disjoint_lock_table(tmp_path: Path):
    assert not patterns_may_overlap("src/a.py", "src/b.py")
    assert patterns_may_overlap("src/a.py", "src/a.py")
    assert not patterns_may_overlap("src/storage/*.py", "src/api/*.py")
    assert not patterns_may_overlap("src/a/**", "src/b/**")
    assert not patterns_may_overlap("src/**/*.py", "src/**/*.md")
    assert not patterns_may_overlap("src/*_a.py", "src/*_b.py")
    assert not patterns_may_overlap("src/*.py", "src/sub/*.py")

    assert patterns_may_overlap("src/**/*.py", "src/a/foo.py")
    assert patterns_may_overlap("**/*", "src/a.py")
    assert patterns_may_overlap("src/**", "src/**/*.py")
    assert patterns_may_overlap("src/**/a.py", "src/*")
    assert pattern_sets_overlap(("src/a.py", "src/b.py"), ("src/b.py", "src/c.py"))
    assert not pattern_sets_overlap(("src/a.py",), ("src/b.py", "tests/*.py"))

    ws = tmp_path / "ws"
    ws.mkdir()
    locks = WorkspaceWriteLockTable()
    l1 = locks.acquire(ws, ("src/a.py",))
    l2 = locks.acquire(ws, ("src/b.py",))  # disjoint -> allowed concurrently!
    l_ro = locks.acquire(ws, ())  # readonly -> always allowed!
    with pytest.raises(JobBusy):
        locks.acquire(ws, ("src/*.py",))
    locks.release(ws, l1)
    locks.release(ws, l2)
    locks.release(ws, l_ro)
    l3 = locks.acquire(ws, ("src/*.py",))
    locks.release(ws, l3)


def test_compile_dag_rejects_cycles_missing_deps_and_parallel_write_overlap(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = Config(base_url="http://127.0.0.1:1/openai/v1", api_key="local-no-auth", workspace=ws)

    def _node(nid: str, writes: list[str], deps: list[str] | None = None):
        return {
            "id": nid,
            "task": f"Do {nid}",
            "depends_on": deps or [],
            "contract": {
                "version": 1,
                "intent": "implement",
                "permissions": {"read_paths": ["**/*"], "write_paths": writes},
            },
        }

    # Cycle
    with pytest.raises(ValueError, match="cycle"):
        compile_dag({"nodes": [_node("a", ["a.py"], ["b"]), _node("b", ["b.py"], ["a"])]}, cfg)

    # Self dependency
    with pytest.raises(ValueError, match="cannot depend on itself"):
        compile_dag({"nodes": [_node("a", ["a.py"], ["a"])]}, cfg)

    # Missing dependency
    with pytest.raises(ValueError, match="unknown node"):
        compile_dag({"nodes": [_node("a", ["a.py"], ["ghost"])]}, cfg)

    # Parallel write overlap rejected
    with pytest.raises(ValueError, match="overlapping write_paths"):
        compile_dag({"nodes": [_node("a", ["src/*.py"]), _node("b", ["src/foo.py"])]}, cfg)

    # Sequential write overlap ALLOWED when ordered by depends_on
    compiled = compile_dag(
        {"nodes": [_node("a", ["src/foo.py"]), _node("b", ["src/foo.py"], ["a"])]},
        cfg,
    )
    assert compiled.topo_order == ("a", "b")


def test_verify_command_allowlist_and_env_sanitization(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()

    cmd, cwd = validate_verify_command(["pytest", "-q", "tests/"], workspace=ws)
    assert cmd[0] == "pytest" and cwd == ws.resolve()

    cmd_py, _ = validate_verify_command(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
        workspace=ws,
    )
    assert cmd_py[0] == str(Path(sys.executable).resolve())

    cmd_pytest_cfg, _ = validate_verify_command(
        ["python", "-m", "pytest", "-c", "pyproject.toml", "-q"],
        workspace=ws,
    )
    assert "-c" in cmd_pytest_cfg

    cmd_uv, _ = validate_verify_command(["uv", "run", "pytest", "-q"], workspace=ws)
    assert cmd_uv[:3] == ("uv", "run", "pytest")

    for bad in (
        ["bash", "-c", "echo hi"],
        ["powershell", "-Command", "dir"],
        ["cmd", "/c", "dir"],
        ["python", "-c", "print(1)"],
        ["python", "-cprint(1)"],
        ["node", "-e", "1+1"],
        ["node", "-p", "1+1"],
        ["python", "-m", "http.server"],
        ["rm", "-rf", "."],
        ["git", "reset", "--hard"],
        ["uv", "run", "bash"],
        ["uv", "run", "python", "-c", "print(1)"],
    ):
        with pytest.raises(ValueError):
            validate_verify_command(bad, workspace=ws)

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-secret-test-12345678")
    monkeypatch.setenv("CUSTOM_SERVICE_TOKEN", "tok-secret-99999999")
    monkeypatch.setenv("GEMINI_GO_SAFE_VAR", "ok")
    sanitized = _sanitized_verify_env()
    assert "OPENCODE_GO_API_KEY" not in sanitized
    assert "CUSTOM_SERVICE_TOKEN" not in sanitized
    assert sanitized.get("GEMINI_GO_SAFE_VAR") == "ok"


def test_dag_true_parallel_execution_and_upstream_handoff(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    barrier = threading.Barrier(3, timeout=5.0)
    seen_combine_prompt: list[str] = []

    def handler(body, headers, idx):
        model = body["model"]
        msgs = body["messages"]
        has_tool = any(m.get("role") == "tool" for m in msgs)
        user_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        if not has_tool:
            for tag in ("m1", "m2", "m3"):
                if f"# Node task ({tag})" in user_text:
                    # All 3 wave-1 nodes MUST reach this barrier concurrently!
                    barrier.wait()
                    time.sleep(0.05)
                    return make_tool_response(
                        model,
                        [(f"w_{tag}", "Write", {"path": f"pkg/{tag}.py", "content": f"VAL = '{tag}'\n"})],
                    )
            if "# Node task (combine)" in user_text:
                seen_combine_prompt.append(user_text)
                return make_tool_response(
                    model,
                    [("w_comb", "Write", {"path": "pkg/combined.py", "content": "ALL = ['m1', 'm2', 'm3']\n"})],
                )
        for tag in ("m1", "m2", "m3"):
            if f"# Node task ({tag})" in user_text:
                return make_text_response(model, f"Exported VAL='{tag}' in pkg/{tag}.py", cache_hit_tokens=50)
        return make_text_response(model, "Created pkg/combined.py combining m1, m2, m3.")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        dag_spec = {
            "version": 1,
            "goal": "Build 3 parallel modules then combine them",
            "shared_context": "Package is pkg.",
            "max_concurrency": 3,
            "nodes": [
                {
                    "id": tag,
                    "task": f"Create pkg/{tag}.py",
                    "contract": {
                        "version": 1,
                        "intent": "implement",
                        "permissions": {
                            "tools": ["Write"],
                            "read_paths": [f"pkg/{tag}.py"],
                            "write_paths": [f"pkg/{tag}.py"],
                        },
                    },
                }
                for tag in ("m1", "m2", "m3")
            ]
            + [
                {
                    "id": "combine",
                    "depends_on": ["m1", "m2", "m3"],
                    "task": "Create pkg/combined.py",
                    "contract": {
                        "version": 1,
                        "intent": "implement",
                        "permissions": {
                            "tools": ["Write", "Read"],
                            "read_paths": ["pkg/*.py"],
                            "write_paths": ["pkg/combined.py"],
                        },
                    },
                }
            ],
        }
        compiled = compile_dag(dag_spec, cfg)
        journal = MutationJournal(tmp_path / "state")
        res = run_dag(compiled, cfg, base_session_id="ses_par", journal=journal)

        assert res["status"] == "completed"
        assert res["counts"]["completed"] == 4
        assert res["workspace_readback"] == "matched"
        assert len(res["changed_files"]) == 4
        assert len(res["transaction_ids"]) == 4
        assert (ws / "pkg" / "combined.py").is_file()

        # Verify upstream handoff injection reached combine node
        assert len(seen_combine_prompt) == 1
        for tag in ("m1", "m2", "m3"):
            assert f"Upstream node `{tag}`" in seen_combine_prompt[0]
            assert f"Exported VAL='{tag}'" in seen_combine_prompt[0]

        # Verify distinct per-node session headers
        node_sessions = {r["headers"]["x-opencode-session"] for r in srv.requests}
        assert len(node_sessions) == 4

        full_text = format_dag_result(res)
        assert "[gemini-go dag handoff]" in full_text
        monkeypatch.setenv("GEMINI_GO_COMPACT", "1")
        compact_text = format_dag_result(res)
        assert "[gemini-go dag compact]" in compact_text


def test_dag_upstream_failure_skips_dependents_while_independent_completes(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()

    def handler(body, headers, idx):
        model = body["model"]
        msgs = body["messages"]
        has_tool = any(m.get("role") == "tool" for m in msgs)
        user_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        if "# Node task (bad)" in user_text:
            return make_text_response(model, "blocked", finish_reason="content_filter")
        if not has_tool and "# Node task (good)" in user_text:
            return make_tool_response(model, [("w1", "Write", {"path": "good.txt", "content": "ok"})])
        return make_text_response(model, "good done")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        compiled = compile_dag(
            {
                "max_concurrency": 2,
                "fail_fast": False,
                "nodes": [
                    {
                        "id": "bad",
                        "task": "Fail intentionally",
                        "max_retries": 0,
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {"read_paths": ["bad.txt"], "write_paths": ["bad.txt"]},
                        },
                    },
                    {
                        "id": "bad_child",
                        "depends_on": ["bad"],
                        "task": "Should be skipped",
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {"read_paths": ["child.txt"], "write_paths": ["child.txt"]},
                        },
                    },
                    {
                        "id": "good",
                        "task": "Write good.txt",
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {"read_paths": ["good.txt"], "write_paths": ["good.txt"]},
                        },
                    },
                ],
            },
            cfg,
        )
        res = run_dag(compiled, cfg, base_session_id="ses_partial", journal=MutationJournal(tmp_path / "state"))
        assert res["status"] == "partial_failure"
        by_id = {n["id"]: n for n in res["nodes"]}
        assert by_id["bad"]["status"] == "failed"
        assert by_id["bad_child"]["status"] == "skipped"
        assert "upstream_failed: bad" in by_id["bad_child"]["error"]
        assert by_id["good"]["status"] == "completed"
        assert (ws / "good.txt").read_text(encoding="utf-8") == "ok"


def test_dag_node_transient_retry_with_journal_recovery(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    retry_prompts: list[str] = []
    calls_for_flaky = {"n": 0}

    def handler(body, headers, idx):
        model = body["model"]
        msgs = body["messages"]
        user_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        calls_for_flaky["n"] += 1
        step = calls_for_flaky["n"]
        if step == 1:
            return make_tool_response(model, [("w1", "Write", {"path": "partial.txt", "content": "already-saved"})])
        if step == 2:
            # Trigger empty response (retryable after 1 internal empty retry -> exhausts with AgentIncompleteResponse)
            return make_text_response(model, "")
        if step == 3:
            return make_text_response(model, "")
        # Attempt 2 of node starts here!
        retry_prompts.append(user_text)
        return make_text_response(model, "Verified partial.txt already committed on disk.")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        compiled = compile_dag(
            {
                "nodes": [
                    {
                        "id": "flaky",
                        "task": "Write partial.txt",
                        "max_retries": 1,
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {
                                "tools": ["Write", "Read", "Edit"],
                                "read_paths": ["partial.txt"],
                                "write_paths": ["partial.txt"],
                            },
                        },
                    }
                ]
            },
            cfg,
        )
        journal = MutationJournal(tmp_path / "state")
        res = run_dag(compiled, cfg, base_session_id="ses_retry", journal=journal)
        assert res["status"] == "completed"
        assert res["nodes"][0]["attempts"] == 2
        assert len(retry_prompts) == 1
        assert "Retry recovery notice" in retry_prompts[0]
        assert "partial.txt" in retry_prompts[0]
        assert res["workspace_readback"] == "matched"
        assert len(res["transaction_ids"]) == 1
        assert (ws / "partial.txt").read_text(encoding="utf-8") == "already-saved"


def test_dag_supervisor_verify_auto_fix_and_reverify_loop(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "tests").mkdir()
    (ws / "tests" / "check_val.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.getcwd())\n"
        "assert 'OPENCODE_GO_API_KEY' not in os.environ, 'API key leaked into verify env!'\n"
        "import app\n"
        "assert app.VALUE == 42, f'expected 42, got {app.VALUE}'\n"
        "print('VERIFY_OK')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-never-leak-to-pytest-9999")

    def handler(body, headers, idx):
        model = body["model"]
        msgs = body["messages"]
        has_tool = any(m.get("role") == "tool" for m in msgs)
        user_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")

        # Worker writes buggy VALUE = 1
        if "# Node task (impl)" in user_text:
            if not has_tool:
                return make_tool_response(model, [("w1", "Write", {"path": "app.py", "content": "VALUE = 1\n"})])
            return make_text_response(model, "Wrote app.py")

        # Supervisor review (glm-5.3)
        if "VERDICT: PASS" in user_text:
            assert model == "glm-5.3"
            if "VERIFY_OK" in user_text and "passed=True" in user_text:
                return make_text_response(model, "VERDICT: PASS\n- Verification passed and app.VALUE == 42.")
            return make_text_response(
                model,
                "VERDICT: NEEDS_FIX\n- app.py sets VALUE = 1 instead of 42.",
            )

        # Auto-fix subagent (deepseek-v4.1-flash)
        if "# Targeted Supervisor Auto-Fix" in user_text:
            assert model == "deepseek-v4.1-flash"
            tool_count = sum(1 for m in msgs if m.get("role") == "tool")
            if tool_count == 0:
                return make_tool_response(model, [("r1", "Read", {"path": "app.py"})])
            if tool_count == 1:
                return make_tool_response(
                    model,
                    [("e1", "Edit", {"path": "app.py", "old_string": "VALUE = 1", "new_string": "VALUE = 42"})],
                )
            return make_text_response(model, "Updated app.py VALUE to 42.")

        raise AssertionError(f"unexpected prompt: {user_text[:200]}")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        compiled = compile_dag(
            {
                "version": 1,
                "goal": "Create app.py with VALUE = 42",
                "nodes": [
                    {
                        "id": "impl",
                        "task": "Write app.py",
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {
                                "tools": ["Write", "Read", "Edit"],
                                "read_paths": ["app.py"],
                                "write_paths": ["app.py"],
                            },
                        },
                    }
                ],
                "supervisor": {
                    "enabled": True,
                    "model": "glm",
                    "fix_model": "deepseek-flash",
                    "verify_command": [sys.executable, "tests/check_val.py"],
                    "auto_fix_rounds": 1,
                },
            },
            cfg,
        )
        journal = MutationJournal(tmp_path / "state")
        res = run_dag(compiled, cfg, base_session_id="ses_sup", journal=journal)

        assert res["status"] == "completed"
        assert res["verification_status"] == "verified"
        assert res["workspace_readback"] == "matched"
        assert res["supervisor"]["status"] == "passed"
        assert res["supervisor"]["verdict"] == "PASS"
        assert res["supervisor"]["auto_fix_rounds_used"] == 1
        assert res["supervisor"]["last_verify"]["passed"] is True
        assert (ws / "app.py").read_text(encoding="utf-8") == "VALUE = 42\n"
        # Both initial Write and Supervisor Edit mutations recorded & tracked
        assert len(res["transaction_ids"]) == 2
        formatted = format_dag_result(res)
        assert "Supervisor Review" in formatted
        assert "VERDICT: PASS" in formatted


def test_background_dag_status_and_cancellation(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    entered = threading.Event()

    def handler(body, headers, idx):
        entered.set()
        time.sleep(0.4)
        return make_tool_response(body["model"], [("g1", "Glob", {"pattern": "*.py"})])

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        compiled = compile_dag(
            {
                "nodes": [
                    {
                        "id": "slow",
                        "task": "Scan slowly",
                        "readonly": True,
                        "contract": {
                            "version": 1,
                            "intent": "readonly_scan",
                            "permissions": {"tools": ["Glob"], "read_paths": ["**/*"], "write_paths": []},
                        },
                    }
                ]
            },
            cfg,
        )
        mgr = DelegationJobManager()
        started = mgr.start_dag(compiled, cfg, session_id="ses_bg_dag")
        dag_id = started["dag_id"]
        assert dag_id.startswith("dag_")
        assert entered.wait(timeout=3.0)

        st_running = mgr.dag_status(dag_id)
        assert st_running["status"] == "running"
        assert st_running["ready"] is False

        cancel_res = mgr.cancel(dag_id)
        assert cancel_res["cancel_requested"] is True

        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = mgr.dag_status(dag_id)
            if st["ready"]:
                break
            time.sleep(0.05)

        final = mgr.dag_result(dag_id)
        assert final["ready"] is True
        assert final["status"] == "cancelled"


def test_v021_wait_dag_fast_confirm_and_self_read_permissions(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "other.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "check_ok.py").write_text(
        "import os, sys; sys.path.insert(0, os.getcwd()); import app; assert app.VALUE == 7\n",
        encoding="utf-8",
    )

    seen_fast_confirm_system: list[str] = []

    def handler(body, headers, idx):
        model = body["model"]
        msgs = body["messages"]
        sys_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "system")
        user_text = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        tool_count = sum(1 for m in msgs if m.get("role") == "tool")

        # Worker writes app.py then reads its own write_path (even though contract read_paths only listed other.py)
        if "# Node task (w)" in user_text:
            if tool_count == 0:
                return make_tool_response(model, [("w1", "Write", {"path": "app.py", "content": "VALUE = 0\n"})])
            if tool_count == 1:
                return make_tool_response(model, [("r1", "Read", {"path": "app.py"})])
            return make_text_response(model, "Wrote and read own app.py")

        if "FAST post-fix confirmation" in user_text:
            seen_fast_confirm_system.append(sys_text)
            return make_text_response(model, "VERDICT: PASS\n- Fast confirm checked only app.py.")

        if "VERDICT: PASS" in user_text:
            return make_text_response(model, "VERDICT: NEEDS_FIX\n- app.py has VALUE = 0 instead of 7.")

        if "# Targeted Supervisor Auto-Fix" in user_text:
            if tool_count == 0:
                return make_tool_response(model, [("r1", "Read", {"path": "app.py"})])
            if tool_count == 1:
                return make_tool_response(
                    model, [("e1", "Edit", {"path": "app.py", "old_string": "VALUE = 0", "new_string": "VALUE = 7"})]
                )
            return make_text_response(model, "Fixed app.py VALUE to 7.")

        raise AssertionError(f"unexpected prompt: {user_text[:180]}")

    with InMemoryOpenCodeGo(handler) as srv:
        cfg = Config(base_url=srv.base_url, api_key="local-no-auth", workspace=ws)
        compiled = compile_dag(
            {
                "nodes": [
                    {
                        "id": "w",
                        "task": "Write app.py",
                        "contract": {
                            "version": 1,
                            "intent": "implement",
                            "permissions": {
                                "tools": ["Write", "Read", "Edit"],
                                "read_paths": ["other.py"],
                                "write_paths": ["app.py"],
                            },
                        },
                    }
                ],
                "supervisor": {
                    "enabled": True,
                    "model": "deepseek-flash",
                    "fix_model": "deepseek-flash",
                    "verify_command": [sys.executable, "tests/check_ok.py"],
                    "auto_fix_rounds": 1,
                    "fast_confirm_on_verify_pass": True,
                },
            },
            cfg,
        )
        mgr = DelegationJobManager()
        started = mgr.start_dag(compiled, cfg, session_id="ses_v021", journal=MutationJournal(tmp_path / "state"))
        did = started["dag_id"]

        # Compact status omits verbose nodes dict by default
        st_compact = mgr.dag_status(did, verbose=False)
        assert "nodes" not in st_compact
        st_verbose = mgr.dag_status(did, verbose=True)
        assert "nodes" in st_verbose

        # wait_dag blocks until finished and returns full result payload
        waited = mgr.wait_dag(did, wait_seconds=10.0)
        assert waited["ready"] is True
        assert waited["status"] == "completed"
        res = waited["result"]
        assert res["policy_violations"] == []
        assert res["supervisor"]["rounds"][-1]["fast_confirm"] is True
        assert len(seen_fast_confirm_system) == 1
        assert "Allowed read_paths: app.py\n" in seen_fast_confirm_system[0]
        assert "other.py" not in seen_fast_confirm_system[0]


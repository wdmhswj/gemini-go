from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from gemini_go_mcp.contract import TaskContractInput, compile_policy
from gemini_go_mcp.safety import SandboxViolation, match_glob_pattern, resolve_workspace_path
from gemini_go_mcp.tools import MutationBudget, ToolContextState, execute_tool


def test_contract_schema_strictness(tmp_path: Path):
    with pytest.raises(ValidationError):
        TaskContractInput.model_validate({"version": True})
    with pytest.raises(ValidationError):
        TaskContractInput.model_validate({"extra_field": 1})
    with pytest.raises(ValidationError):
        TaskContractInput.model_validate({"permissions": {"tools": ["Bash"]}})
    with pytest.raises(ValueError, match="readonly contract must not declare write_paths"):
        compile_policy(
            {"permissions": {"read_paths": ["a.txt"], "write_paths": ["a.txt"]}},
            readonly=True,
            workspace=tmp_path,
        )
    with pytest.raises(ValueError, match="cannot enable mutation tool"):
        compile_policy(
            {"permissions": {"tools": ["Write"], "read_paths": ["a.txt"], "write_paths": []}},
            readonly=True,
            workspace=tmp_path,
        )


def test_glob_and_path_jail(tmp_path: Path):
    assert match_glob_pattern("foo.py", "**/*.py")
    assert match_glob_pattern("a/b/foo.py", "**/*.py")
    assert match_glob_pattern("a/b/c.txt", "**/*")
    assert match_glob_pattern(".env.local", "**/.env.*")
    assert match_glob_pattern(".env", ".env")
    assert match_glob_pattern("./.env.local", "**/.env.*")
    assert not match_glob_pattern("src/app.js", "**/*.py")

    dotfile_policy = compile_policy(
        {"permissions": {"read_paths": [".github/ci.yml", "./.gitignore"]}},
        readonly=True,
        workspace=tmp_path,
    )
    assert dotfile_policy.read_paths == (".github/ci.yml", ".gitignore")

    with pytest.raises(SandboxViolation):
        resolve_workspace_path(tmp_path, "../escape.txt")
    with pytest.raises(SandboxViolation):
        resolve_workspace_path(tmp_path, "C:\\Windows\\System32\\cmd.exe")
    with pytest.raises(SandboxViolation):
        resolve_workspace_path(tmp_path, "/etc/passwd")


def test_tools_crud_and_policy_enforcement(tmp_path: Path):
    (tmp_path / "existing.txt").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"hello\x00world")

    policy = compile_policy(
        {
            "permissions": {
                "tools": ["Read", "Write", "Edit", "Glob", "Grep", "NotebookEdit"],
                "read_paths": ["**/*"],
                "write_paths": ["new.txt", "existing.txt", "nb.ipynb"],
            }
        },
        readonly=False,
        workspace=tmp_path,
    )
    state = ToolContextState(workspace=tmp_path, policy=policy, mutation_budget=MutationBudget(limit=100_000))

    # Built-in deny blocks .env even though read_paths is **/*
    assert "denied" in execute_tool("Read", {"path": ".env"}, state).lower()
    # Binary rejection
    assert "binary" in execute_tool("Read", {"path": "bin.dat"}, state).lower()
    # Read with offset/limit
    assert execute_tool("Read", {"path": "existing.txt", "offset": 1, "limit": 1}, state) == "beta"
    # Write creates new file; second Write fails
    assert execute_tool("Write", {"path": "new.txt", "content": "hello"}, state).startswith("OK:")
    assert "already exists" in execute_tool("Write", {"path": "new.txt", "content": "x"}, state)
    # Unauthorized write blocked
    assert "not authorized" in execute_tool("Write", {"path": "blocked.txt", "content": "x"}, state)
    # Edit requires unique match unless replace_all=True
    assert "appears 2 times" in execute_tool(
        "Edit", {"path": "existing.txt", "old_string": "alpha", "new_string": "omega"}, state
    )
    assert execute_tool(
        "Edit",
        {"path": "existing.txt", "old_string": "alpha", "new_string": "omega", "replace_all": True},
        state,
    ).startswith("OK: replaced 2")
    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "omega\nbeta\nomega\n"
    # Glob & Grep hide .env
    glob_out = execute_tool("Glob", {"pattern": "**/*"}, state)
    assert "existing.txt" in glob_out and ".env" not in glob_out
    grep_out = execute_tool("Grep", {"pattern": "omega"}, state)
    assert "existing.txt:1: omega" in grep_out and "SECRET" not in grep_out
    # NotebookEdit insert -> replace -> delete
    assert execute_tool(
        "NotebookEdit", {"path": "nb.ipynb", "edit_mode": "insert", "new_source": "x = 1"}, state
    ).startswith("OK: inserted")
    assert execute_tool(
        "NotebookEdit", {"path": "nb.ipynb", "edit_mode": "replace", "cell_index": 0, "new_source": "x = 2"}, state
    ).startswith("OK: replaced")
    nb = json.loads((tmp_path / "nb.ipynb").read_text(encoding="utf-8"))
    assert nb["cells"][0]["source"] == ["x = 2"]
    assert execute_tool(
        "NotebookEdit", {"path": "nb.ipynb", "edit_mode": "delete", "cell_index": 0}, state
    ).startswith("OK: deleted")


def test_edit_charges_delta_bytes_not_whole_file(tmp_path: Path):
    big = tmp_path / "large.txt"
    big.write_text("x" * 20_000 + "\nTARGET_LINE\n", encoding="utf-8")
    policy = compile_policy(
        {"permissions": {"tools": ["Edit"], "read_paths": ["large.txt"], "write_paths": ["large.txt"]}},
        readonly=False,
        workspace=tmp_path,
    )
    # Budget is far smaller than the 20KB file, yet big enough for the replaced snippet.
    budget = MutationBudget(limit=100)
    state = ToolContextState(workspace=tmp_path, policy=policy, mutation_budget=budget)
    out = execute_tool(
        "Edit",
        {"path": "large.txt", "old_string": "TARGET_LINE", "new_string": "UPDATED_LINE"},
        state,
    )
    assert out.startswith("OK: replaced 1")
    assert budget.used == len(b"UPDATED_LINE")
    assert "UPDATED_LINE" in big.read_text(encoding="utf-8")

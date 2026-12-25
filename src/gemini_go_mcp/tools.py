"""Bounded, contract-enforced workspace tools for OpenCode Go subagents."""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .contract import EffectivePolicy
from .journal import MutationJournal, MutationRecord, make_record
from .safety import (
    MAX_TEXT_FILE_BYTES,
    SandboxViolation,
    atomic_write_text,
    match_glob_pattern,
    read_bytes_with_identity,
    read_text_with_identity,
    resolve_workspace_path,
)

MAX_TOOL_OUTPUT_CHARS = 50_000
MAX_WRITE_BYTES = 5_000_000
MAX_GLOB_RESULTS = 500
MAX_GREP_FILES = 10_000
MAX_GREP_LINE_CHARS = 2_000
MAX_GREP_PATTERN_CHARS = 500


class ResourceBudgetExceeded(RuntimeError):
    """Raised when a mutation or tool limit is exceeded."""


@dataclass
class MutationBudget:
    limit: int = MAX_WRITE_BYTES
    used: int = 0

    def reserve(self, size_bytes: int) -> None:
        if self.used + size_bytes > self.limit:
            raise ResourceBudgetExceeded(
                f"mutation byte budget exceeded ({self.used + size_bytes} > {self.limit})"
            )
        self.used += size_bytes


@dataclass
class ToolContextState:
    workspace: Path
    policy: EffectivePolicy
    mutation_budget: MutationBudget
    journal: MutationJournal | None = None
    mutations: list[MutationRecord] = field(default_factory=list)
    policy_violations: list[str] = field(default_factory=list)


_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "Read": {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a UTF-8 text file within the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "offset": {"type": "integer", "description": "0-based starting line index."},
                    "limit": {"type": "integer", "description": "Maximum number of lines to return."},
                },
                "required": ["path"],
            },
        },
    },
    "Write": {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Create a NEW UTF-8 text file in the workspace. Fails if file already exists; use Edit for existing files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "content": {"type": "string", "description": "Full UTF-8 file content."},
                },
                "required": ["path", "content"],
            },
        },
    },
    "Edit": {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Replace exact text inside an existing workspace file using optimistic locking.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "old_string": {"type": "string", "description": "Exact existing text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace all occurrences when true."},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    "Glob": {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "Find authorized workspace files matching a glob pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as '**/*.py'."},
                    "path": {"type": "string", "description": "Optional workspace-relative subdirectory."},
                },
                "required": ["pattern"],
            },
        },
    },
    "Grep": {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Search authorized workspace text files with a regular expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern."},
                    "path": {"type": "string", "description": "Optional workspace-relative subdirectory."},
                    "glob": {"type": "string", "description": "File filter glob (default '**/*')."},
                    "max_matches": {"type": "integer", "description": "Maximum matches (1..1000)."},
                },
                "required": ["pattern"],
            },
        },
    },
    "NotebookEdit": {
        "type": "function",
        "function": {
            "name": "NotebookEdit",
            "description": "Replace, insert, or delete a cell in a Jupyter .ipynb notebook.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative .ipynb path."},
                    "edit_mode": {"type": "string", "enum": ["replace", "insert", "delete"]},
                    "new_source": {"type": "string", "description": "Cell source text."},
                    "cell_id": {"type": "string", "description": "Target cell id."},
                    "cell_index": {"type": "integer", "description": "Target 0-based cell index."},
                    "cell_type": {"type": "string", "enum": ["code", "markdown"]},
                },
                "required": ["path"],
            },
        },
    },
}


def build_tool_schemas(allowed_tools: tuple[str, ...]) -> list[dict[str, Any]]:
    return [_TOOL_SCHEMAS[name] for name in allowed_tools if name in _TOOL_SCHEMAS]


def _truncate(text: str) -> str:
    if len(text) > MAX_TOOL_OUTPUT_CHARS:
        return (
            text[:MAX_TOOL_OUTPUT_CHARS]
            + f"\n... [truncated, total {len(text)} chars, showing first {MAX_TOOL_OUTPUT_CHARS}]"
        )
    return text


def _record_mutation(state: ToolContextState, rec: MutationRecord) -> None:
    state.mutations.append(rec)
    if state.journal is not None:
        state.journal.record(state.workspace, rec)


def _walk_authorized_files(
    workspace: Path,
    policy: EffectivePolicy,
    subdir: str,
    file_glob: str,
):
    root = workspace.resolve()
    if subdir:
        start_abs, _ = resolve_workspace_path(root, subdir)
        if not start_abs.exists():
            raise FileNotFoundError(f"directory not found: {subdir}")
        if not start_abs.is_dir():
            raise ValueError(f"not a directory: {subdir}")
    else:
        start_abs = root

    for dirpath, dirnames, filenames in os.walk(start_abs, followlinks=False):
        current = Path(dirpath)
        # Prune symlinks and denied directories like .git/.ssh/.gemini
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            cand = current / d
            if cand.is_symlink():
                continue
            rel_dir = cand.relative_to(root).as_posix()
            if d in {".git", ".hg", ".svn", "__pycache__", "node_modules"}:
                continue
            if policy.is_denied(rel_dir + "/x", cand):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = current / fname
            if fpath.is_symlink():
                continue
            rel = fpath.relative_to(root).as_posix()
            if policy.check_read(rel, fpath) is not None:
                continue
            if match_glob_pattern(rel, file_glob):
                yield fpath, rel


def _exec_read(args: dict, state: ToolContextState) -> str:
    raw_path = args.get("path", "")
    abs_path, rel = resolve_workspace_path(state.workspace, raw_path)
    if err := state.policy.check_read(rel, abs_path):
        state.policy_violations.append(err)
        return f"ERROR: {err}"
    try:
        text, _ident = read_text_with_identity(abs_path, max_bytes=MAX_TEXT_FILE_BYTES)
    except FileNotFoundError:
        return f"ERROR: file not found: {rel}"
    except ValueError as exc:
        return f"ERROR: {exc}"
    if "offset" in args or "limit" in args:
        offset = args.get("offset", 0)
        limit = args.get("limit")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            return "ERROR: offset must be a non-negative integer"
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
            return "ERROR: limit must be a non-negative integer"
        lines = text.splitlines()
        end = offset + limit if limit is not None else len(lines)
        text = "\n".join(lines[offset:end])
    return _truncate(text)


def _exec_write(args: dict, state: ToolContextState) -> str:
    raw_path = args.get("path", "")
    content = args.get("content")
    if not isinstance(content, str):
        return "ERROR: 'content' must be a string"
    size = len(content.encode("utf-8", errors="replace"))
    if size > MAX_WRITE_BYTES:
        return f"ERROR: content exceeds {MAX_WRITE_BYTES} bytes"
    abs_path, rel = resolve_workspace_path(state.workspace, raw_path, allow_missing_leaf=True)
    if err := state.policy.check_write(rel, abs_path):
        state.policy_violations.append(err)
        return f"ERROR: {err}"
    state.mutation_budget.reserve(size)
    tid = uuid.uuid4().hex
    try:
        ident = atomic_write_text(abs_path, content, must_not_exist=True)
    except FileExistsError:
        return f"ERROR: file already exists: {rel}; use Edit for existing files"
    except Exception as exc:
        _record_mutation(
            state,
            make_record(
                transaction_id=tid,
                path=rel,
                tool="Write",
                status="failed",
                before_sha256=None,
                after_sha256=None,
                bytes_written=0,
                warning=str(exc),
            ),
        )
        return f"ERROR: failed to write {rel}: {exc}"
    _record_mutation(
        state,
        make_record(
            transaction_id=tid,
            path=rel,
            tool="Write",
            status="committed",
            before_sha256=None,
            after_sha256=ident.sha256,
            bytes_written=ident.size,
        ),
    )
    return f"OK: wrote {len(content)} chars to {rel}"


def _exec_edit(args: dict, state: ToolContextState) -> str:
    raw_path = args.get("path", "")
    old = args.get("old_string")
    new = args.get("new_string")
    replace_all = args.get("replace_all", False)
    if not isinstance(old, str) or not old:
        return "ERROR: 'old_string' must be a non-empty string"
    if not isinstance(new, str):
        return "ERROR: 'new_string' must be a string"
    if not isinstance(replace_all, bool):
        return "ERROR: 'replace_all' must be a boolean"

    abs_path, rel = resolve_workspace_path(state.workspace, raw_path)
    if err := state.policy.check_write(rel, abs_path):
        state.policy_violations.append(err)
        return f"ERROR: {err}"
    try:
        text, ident = read_text_with_identity(abs_path, max_bytes=MAX_WRITE_BYTES)
    except FileNotFoundError:
        return f"ERROR: file not found: {rel}"
    except ValueError as exc:
        return f"ERROR: {exc}"

    count = text.count(old)
    if count == 0:
        return f"ERROR: old_string not found in {rel}"
    if count > 1 and not replace_all:
        return (
            f"ERROR: old_string appears {count} times in {rel}; "
            "use replace_all=true or provide more context"
        )
    new_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    replacements = count if replace_all else 1
    size = len(new_text.encode("utf-8", errors="replace"))
    if size > MAX_WRITE_BYTES:
        return f"ERROR: edited content exceeds {MAX_WRITE_BYTES} bytes"

    # Charge mutation budget by delta/replaced bytes rather than whole-file size
    # so small Edit calls on large files aren't falsely blocked by tight limits.
    charge_bytes = max(1, len(new.encode("utf-8", errors="replace")) * replacements)
    state.mutation_budget.reserve(charge_bytes)
    tid = uuid.uuid4().hex
    try:
        after = atomic_write_text(abs_path, new_text, expected_sha256=ident.sha256)
    except Exception as exc:
        _record_mutation(
            state,
            make_record(
                transaction_id=tid,
                path=rel,
                tool="Edit",
                status="failed",
                before_sha256=ident.sha256,
                after_sha256=None,
                bytes_written=0,
                warning=str(exc),
            ),
        )
        return f"ERROR: failed to edit {rel}: {exc}"
    _record_mutation(
        state,
        make_record(
            transaction_id=tid,
            path=rel,
            tool="Edit",
            status="committed",
            before_sha256=ident.sha256,
            after_sha256=after.sha256,
            bytes_written=after.size,
        ),
    )
    return f"OK: replaced {replacements} occurrence(s) in {rel}"


def _exec_glob(args: dict, state: ToolContextState) -> str:
    pattern = args.get("pattern", "")
    subdir = args.get("path", "")
    if not isinstance(pattern, str) or not pattern:
        return "ERROR: missing required 'pattern' argument"
    if not isinstance(subdir, str):
        return "ERROR: 'path' must be a string"
    matches: list[str] = []
    truncated = False
    try:
        for _fpath, rel in _walk_authorized_files(state.workspace, state.policy, subdir, pattern):
            matches.append(rel)
            if len(matches) >= MAX_GLOB_RESULTS:
                truncated = True
                break
    except (FileNotFoundError, ValueError, SandboxViolation) as exc:
        return f"ERROR: {exc}"
    matches.sort()
    header = f"Found {'at least ' if truncated else ''}{len(matches)} match(es)"
    if truncated:
        header += f" (limit {MAX_GLOB_RESULTS} reached)"
    return _truncate(header + (":\n" + "\n".join(matches) if matches else ""))


def _exec_grep(args: dict, state: ToolContextState) -> str:
    pattern = args.get("pattern", "")
    subdir = args.get("path", "")
    file_glob = args.get("glob", "**/*")
    max_matches = args.get("max_matches", 100)
    if not isinstance(pattern, str) or not pattern:
        return "ERROR: missing required 'pattern' argument"
    if len(pattern) > MAX_GREP_PATTERN_CHARS:
        return f"ERROR: regex pattern exceeds {MAX_GREP_PATTERN_CHARS} chars"
    if not isinstance(subdir, str) or not isinstance(file_glob, str) or not file_glob:
        return "ERROR: invalid 'path' or 'glob' argument"
    if isinstance(max_matches, bool) or not isinstance(max_matches, int) or not 1 <= max_matches <= 1000:
        return "ERROR: 'max_matches' must be an integer in 1..1000"
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"ERROR: invalid regex pattern: {exc}"

    results: list[str] = []
    scanned = 0
    truncated = False
    try:
        for fpath, rel in _walk_authorized_files(state.workspace, state.policy, subdir, file_glob):
            scanned += 1
            if scanned > MAX_GREP_FILES:
                truncated = True
                break
            try:
                data, _ident = read_bytes_with_identity(fpath, max_bytes=MAX_TEXT_FILE_BYTES)
            except (OSError, ValueError):
                continue
            if b"\x00" in data[:8192]:
                continue
            for line_no, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
                if not regex.search(line):
                    continue
                shown = line[:MAX_GREP_LINE_CHARS]
                if len(line) > MAX_GREP_LINE_CHARS:
                    shown += "... [truncated]"
                results.append(f"{rel}:{line_no}: {shown}")
                if len(results) >= max_matches:
                    truncated = True
                    break
            if truncated:
                break
    except (FileNotFoundError, ValueError, SandboxViolation) as exc:
        return f"ERROR: {exc}"

    if not results:
        return f"No matches found for pattern: {pattern}"
    header = f"Found {len(results)} match(es)" + (" (results incomplete)" if truncated else "")
    return _truncate(header + ":\n" + "\n".join(results))


def _new_notebook() -> dict:
    return {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _exec_notebook_edit(args: dict, state: ToolContextState) -> str:
    raw_path = args.get("path", "")
    mode = args.get("edit_mode", "replace")
    if not isinstance(raw_path, str) or not raw_path.endswith(".ipynb"):
        return "ERROR: 'path' must end with .ipynb"
    if mode not in ("replace", "insert", "delete"):
        return "ERROR: edit_mode must be replace, insert, or delete"
    abs_path, rel = resolve_workspace_path(state.workspace, raw_path, allow_missing_leaf=(mode == "insert"))
    if err := state.policy.check_write(rel, abs_path):
        state.policy_violations.append(err)
        return f"ERROR: {err}"

    before_sha: str | None = None
    if abs_path.exists():
        text, ident = read_text_with_identity(abs_path, max_bytes=MAX_WRITE_BYTES)
        before_sha = ident.sha256
        try:
            nb = json.loads(text)
        except json.JSONDecodeError as exc:
            return f"ERROR: invalid notebook JSON: {exc}"
        if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
            return "ERROR: notebook missing 'cells' list"
    elif mode == "insert":
        nb = _new_notebook()
    else:
        return f"ERROR: notebook not found: {rel}"

    cells: list = nb["cells"]
    cell_id = args.get("cell_id")
    cell_index = args.get("cell_index")
    index: int | None = None
    if cell_id is not None:
        for i, cell in enumerate(cells):
            if isinstance(cell, dict) and cell.get("id") == cell_id:
                index = i
                break
        if index is None and mode != "insert":
            return f"ERROR: cell_id {cell_id!r} not found"
    elif cell_index is not None:
        if isinstance(cell_index, bool) or not isinstance(cell_index, int):
            return "ERROR: cell_index must be an integer"
        if 0 <= cell_index < len(cells):
            index = cell_index
        elif mode != "insert":
            return f"ERROR: cell_index {cell_index} out of range"
    elif mode != "insert":
        return "ERROR: replace/delete require cell_id or cell_index"

    source = args.get("new_source", "")
    if mode in ("replace", "insert") and not isinstance(source, str):
        return "ERROR: new_source must be a string"
    lines = source.splitlines(keepends=True) if source else [""]

    if mode == "replace":
        assert index is not None
        cell = cells[index]
        cell["source"] = lines
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        msg = f"OK: replaced cell at index {index}"
    elif mode == "insert":
        cell_type = args.get("cell_type", "code")
        if cell_type not in ("code", "markdown"):
            return "ERROR: cell_type must be code or markdown"
        new_cell: dict[str, Any] = {
            "cell_type": cell_type,
            "id": uuid.uuid4().hex[:8],
            "source": lines,
            "metadata": {},
        }
        if cell_type == "code":
            new_cell.update({"outputs": [], "execution_count": None})
        at = index + 1 if index is not None else len(cells)
        cells.insert(at, new_cell)
        msg = f"OK: inserted {cell_type} cell at index {at}"
    else:
        assert index is not None
        cells.pop(index)
        msg = f"OK: deleted cell at index {index}"

    rendered = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    size = len(rendered.encode("utf-8"))
    if size > MAX_WRITE_BYTES:
        return f"ERROR: notebook exceeds {MAX_WRITE_BYTES} bytes"
    charge_bytes = size if before_sha is None else max(1, len(source.encode("utf-8", errors="replace")))
    state.mutation_budget.reserve(charge_bytes)
    tid = uuid.uuid4().hex
    after = atomic_write_text(
        abs_path,
        rendered,
        expected_sha256=before_sha,
        must_not_exist=(before_sha is None),
    )
    _record_mutation(
        state,
        make_record(
            transaction_id=tid,
            path=rel,
            tool="NotebookEdit",
            status="committed",
            before_sha256=before_sha,
            after_sha256=after.sha256,
            bytes_written=after.size,
        ),
    )
    return f"{msg} (total cells: {len(cells)})"


_HANDLERS = {
    "Read": _exec_read,
    "Write": _exec_write,
    "Edit": _exec_edit,
    "Glob": _exec_glob,
    "Grep": _exec_grep,
    "NotebookEdit": _exec_notebook_edit,
}


def execute_tool(name: str, args: object, state: ToolContextState) -> str:
    if not isinstance(name, str):
        return "ERROR: tool name must be a string"
    if not isinstance(args, dict):
        return "ERROR: tool arguments must be a JSON object"
    if err := state.policy.check_tool(name):
        state.policy_violations.append(err)
        return f"ERROR: {err}"
    handler = _HANDLERS.get(name)
    if handler is None:
        return f"ERROR: unknown tool {name!r}"
    try:
        return handler(args, state)
    except ResourceBudgetExceeded:
        raise
    except SandboxViolation as exc:
        state.policy_violations.append(str(exc))
        return f"ERROR: {exc}"
    except Exception as exc:
        return f"ERROR: {exc}"

"""Structured TaskContext with explicit *.context.json fact selection."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .contract import EffectivePolicy
from .safety import SandboxViolation, has_glob_meta, match_glob_pattern, resolve_workspace_path

MAX_CONTEXT_KEYS = 12
MAX_CONTEXT_FILE_BYTES = 65_536
MAX_RENDERED_CONTEXT_CHARS = 4_096


class ContextError(ValueError):
    """Raised when structured TaskContext or its fact file is invalid."""


class _DuplicateFactKey(ValueError):
    pass


def _strict_fact_object(pairs: list[tuple[str, object]]) -> dict[str, str]:
    obj: dict[str, str] = {}
    for k, v in pairs:
        if k in obj:
            raise _DuplicateFactKey(f"duplicate key {k!r} in context JSON")
        if not isinstance(v, str):
            raise ValueError(f"value for key {k!r} must be a string")
        obj[k] = v
    return obj


class TaskContext(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    goal: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CONTEXT_CHARS)
    decisions: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CONTEXT_CHARS)
    interfaces: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CONTEXT_CHARS)
    delta: str | None = Field(default=None, min_length=1, max_length=MAX_RENDERED_CONTEXT_CHARS)
    keys: list[str] | None = Field(default=None, min_length=1, max_length=MAX_CONTEXT_KEYS * 2)


def _find_context_file(policy: EffectivePolicy) -> str:
    if "Read" not in policy.allowed_tools:
        raise ContextError("loading context keys requires 'Read' in contract permissions.tools")
    candidates: list[str] = []
    for pat in policy.read_paths:
        if pat.endswith(".context.json"):
            if has_glob_meta(pat):
                raise ContextError(f"context file must be explicitly named without globs: {pat!r}")
            candidates.append(pat)
    unique = list(dict.fromkeys(candidates))
    if len(unique) != 1:
        raise ContextError(
            "context.keys requires exactly one explicit read-only *.context.json in read_paths"
        )
    rel = unique[0]
    if any(match_glob_pattern(rel, wp) for wp in policy.write_paths):
        raise ContextError(f"context file {rel!r} must not be writable")
    if policy.is_denied(rel):
        raise ContextError(f"context file {rel!r} is denied by policy")
    return rel


def _load_facts(rel: str, workspace: Path) -> dict[str, str]:
    try:
        abs_path, norm_rel = resolve_workspace_path(workspace, rel)
    except SandboxViolation as exc:
        raise ContextError(str(exc)) from None
    if not abs_path.is_file():
        raise ContextError(f"context file not found: {norm_rel}")
    data = abs_path.read_bytes()
    if len(data) > MAX_CONTEXT_FILE_BYTES:
        raise ContextError(f"context file exceeds {MAX_CONTEXT_FILE_BYTES} bytes: {norm_rel}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContextError(f"context file must be UTF-8: {norm_rel}") from exc
    try:
        parsed = json.loads(text, object_pairs_hook=_strict_fact_object)
    except _DuplicateFactKey as exc:
        raise ContextError(str(exc)) from None
    except ValueError as exc:
        raise ContextError(f"invalid context JSON ({norm_rel}): {exc}") from None
    if not isinstance(parsed, dict) or not parsed:
        raise ContextError(f"context file must be a non-empty JSON object: {norm_rel}")
    return parsed


def render_context(ctx: TaskContext, policy: EffectivePolicy, workspace: Path) -> str:
    payload: dict[str, object] = {}
    for field_name in ("goal", "decisions", "interfaces", "delta"):
        value = getattr(ctx, field_name)
        if value is not None:
            payload[field_name] = value

    if ctx.keys is not None:
        dedup_keys: list[str] = []
        for raw_key in ctx.keys:
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ContextError("context.keys must contain non-empty strings")
            k = raw_key.strip()
            if k not in dedup_keys:
                dedup_keys.append(k)
        if len(dedup_keys) > MAX_CONTEXT_KEYS:
            raise ContextError(f"at most {MAX_CONTEXT_KEYS} unique context keys are allowed")
        rel = _find_context_file(policy)
        facts = _load_facts(rel, workspace)
        selected: dict[str, str] = {}
        for k in dedup_keys:
            if k not in facts:
                raise ContextError(f"context key {k!r} not found in {rel}")
            selected[k] = facts[k]
        payload["project_facts"] = selected

    if not payload:
        raise ContextError("TaskContext must specify at least one field or key")

    rendered = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if len(rendered) > MAX_RENDERED_CONTEXT_CHARS:
        raise ContextError(
            f"expanded TaskContext is {len(rendered)} chars (limit {MAX_RENDERED_CONTEXT_CHARS})"
        )
    return rendered

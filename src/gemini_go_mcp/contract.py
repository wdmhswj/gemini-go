"""Strict Task Contract schema and compiled effective permission policy."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .safety import BUILTIN_DENY_PATTERNS, is_under_any, match_glob_pattern, strip_dot_slash

MAX_TOOL_CALLS_PER_RUN = 100
MAX_MUTATION_BYTES_PER_RUN = 5_000_000
MAX_LIST_ITEMS = 64
MAX_PATH_PATTERN_CHARS = 256
MAX_TEXT_CHARS = 500

PathPattern = Annotated[str, Field(min_length=1, max_length=MAX_PATH_PATTERN_CHARS)]
ContractText = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)]
ContractTool = Literal["Read", "Write", "Edit", "Glob", "Grep", "NotebookEdit"]

CODING_TOOLS: tuple[str, ...] = ("Read", "Write", "Edit", "Glob", "Grep", "NotebookEdit")
READONLY_TOOLS: tuple[str, ...] = ("Read", "Glob", "Grep")
MUTATION_TOOL_NAMES: frozenset[str] = frozenset({"Write", "Edit", "NotebookEdit"})


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ContractPermissionsInput(_StrictModel):
    tools: list[ContractTool] | None = Field(
        default=None,
        max_length=6,
        description="Optional subset of tools. Shell/Bash is intentionally unavailable.",
    )
    read_paths: list[PathPattern] = Field(
        default_factory=lambda: ["**/*"],
        max_length=MAX_LIST_ITEMS,
        description="Workspace-relative paths/globs allowed for reading.",
    )
    write_paths: list[PathPattern] = Field(
        default_factory=list,
        max_length=MAX_LIST_ITEMS,
        description="Workspace-relative paths/globs allowed for creating or modifying.",
    )
    deny_paths: list[PathPattern] = Field(
        default_factory=list,
        max_length=max(1, MAX_LIST_ITEMS - len(BUILTIN_DENY_PATTERNS)),
        description="Additional deny patterns. Built-in credential denies remain active.",
    )


class ContractConstraintsInput(_StrictModel):
    must_not_change: list[ContractText] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    success_checks: list[ContractText] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    expected_outputs: list[ContractText] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)


class ContractLimitsInput(_StrictModel):
    max_tool_calls: int = Field(
        default=MAX_TOOL_CALLS_PER_RUN, ge=1, le=MAX_TOOL_CALLS_PER_RUN
    )
    max_mutation_bytes: int = Field(
        default=MAX_MUTATION_BYTES_PER_RUN, ge=1, le=MAX_MUTATION_BYTES_PER_RUN
    )


class TaskContractInput(_StrictModel):
    version: Literal[1] = Field(default=1, description="Task Contract schema version.")
    intent: Literal["implement", "readonly_scan", "audit", "review"] = Field(
        default="implement",
        description="Class of delegated work.",
    )
    permissions: ContractPermissionsInput = Field(default_factory=ContractPermissionsInput)
    constraints: ContractConstraintsInput = Field(default_factory=ContractConstraintsInput)
    limits: ContractLimitsInput = Field(default_factory=ContractLimitsInput)

    @field_validator("version", mode="before")
    @classmethod
    def _require_int_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("version must be integer 1")
        return value


def _validate_pattern(pattern: str, field_name: str) -> str:
    clean = pattern.replace("\\", "/").strip()
    if not clean or "\x00" in clean:
        raise ValueError(f"invalid pattern in {field_name}: {pattern!r}")
    if clean.startswith("/") or (len(clean) >= 2 and clean[1] == ":" and clean[0].isalpha()):
        raise ValueError(f"absolute pattern rejected in {field_name}: {pattern!r}")
    if ".." in clean.split("/"):
        raise ValueError(f"parent traversal pattern rejected in {field_name}: {pattern!r}")
    return strip_dot_slash(clean)


@dataclass(frozen=True)
class EffectivePolicy:
    version: int
    intent: str
    readonly: bool
    allowed_tools: tuple[str, ...]
    read_paths: tuple[str, ...]
    write_paths: tuple[str, ...]
    deny_paths: tuple[str, ...]
    must_not_change: tuple[str, ...]
    success_checks: tuple[str, ...]
    expected_outputs: tuple[str, ...]
    max_tool_calls: int
    max_mutation_bytes: int
    runtime_roots: tuple[Path, ...]

    def is_denied(self, rel_posix: str, abs_path: Path | None = None) -> bool:
        if abs_path is not None and self.runtime_roots and is_under_any(abs_path, self.runtime_roots):
            return True
        return any(match_glob_pattern(rel_posix, pat) for pat in self.deny_paths)

    def check_read(self, rel_posix: str, abs_path: Path | None = None) -> str | None:
        if self.is_denied(rel_posix, abs_path):
            return f"access denied by policy for read path: {rel_posix}"
        if any(match_glob_pattern(rel_posix, pat) for pat in self.read_paths):
            return None
        return f"read path is not authorized by contract: {rel_posix}"

    def check_write(self, rel_posix: str, abs_path: Path | None = None) -> str | None:
        if self.readonly:
            return "write access is disabled in readonly contract mode"
        if self.is_denied(rel_posix, abs_path):
            return f"access denied by policy for write path: {rel_posix}"
        if any(match_glob_pattern(rel_posix, pat) for pat in self.write_paths):
            return None
        return f"write path is not authorized by contract: {rel_posix}"

    def check_tool(self, name: str) -> str | None:
        if name not in self.allowed_tools:
            return f"tool '{name}' is not allowed by task contract"
        return None

    def prompt_instructions(self) -> str:
        lines = [
            f"Contract intent: {self.intent} ({'readonly' if self.readonly else 'coding'})",
            f"Allowed read_paths: {', '.join(self.read_paths) or '(none)'}",
            f"Allowed write_paths: {', '.join(self.write_paths) or '(none)'}",
            f"Limits: max_tool_calls={self.max_tool_calls}, max_mutation_bytes={self.max_mutation_bytes}",
        ]
        if self.must_not_change:
            lines.append("Must not change: " + "; ".join(self.must_not_change))
        if self.success_checks:
            lines.append("Success checks: " + "; ".join(self.success_checks))
        if self.expected_outputs:
            lines.append("Expected outputs: " + "; ".join(self.expected_outputs))
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "intent": self.intent,
            "readonly": self.readonly,
            "tools": list(self.allowed_tools),
            "read_paths": list(self.read_paths),
            "write_paths": list(self.write_paths),
            "max_tool_calls": self.max_tool_calls,
            "max_mutation_bytes": self.max_mutation_bytes,
            "success_checks": list(self.success_checks),
            "must_not_change": list(self.must_not_change),
            "expected_outputs": list(self.expected_outputs),
        }


def compile_policy(
    contract: TaskContractInput | dict,
    *,
    readonly: bool,
    workspace: Path,
    allowed_server_tools: tuple[str, ...] = CODING_TOOLS,
    runtime_roots: tuple[Path, ...] = (),
) -> EffectivePolicy:
    parsed = (
        contract
        if isinstance(contract, TaskContractInput)
        else TaskContractInput.model_validate(contract)
    )
    read_paths = tuple(
        _validate_pattern(p, "permissions.read_paths") for p in parsed.permissions.read_paths
    )
    write_paths = tuple(
        _validate_pattern(p, "permissions.write_paths") for p in parsed.permissions.write_paths
    )
    extra_deny = tuple(
        _validate_pattern(p, "permissions.deny_paths") for p in parsed.permissions.deny_paths
    )
    deny_paths = tuple(dict.fromkeys((*BUILTIN_DENY_PATTERNS, *extra_deny)))

    if readonly:
        if write_paths:
            raise ValueError("readonly contract must not declare write_paths")
        requested_tools = (
            tuple(parsed.permissions.tools)
            if parsed.permissions.tools is not None
            else READONLY_TOOLS
        )
        forbidden = [t for t in requested_tools if t in MUTATION_TOOL_NAMES]
        if forbidden:
            raise ValueError(
                f"readonly contract cannot enable mutation tool(s): {', '.join(forbidden)}"
            )
        base_allowed = tuple(t for t in READONLY_TOOLS if t in allowed_server_tools)
    else:
        requested_tools = (
            tuple(parsed.permissions.tools)
            if parsed.permissions.tools is not None
            else tuple(t for t in CODING_TOOLS if t in allowed_server_tools)
        )
        base_allowed = allowed_server_tools

    if not requested_tools:
        raise ValueError("contract permissions.tools must include at least one tool")
    disallowed = [t for t in requested_tools if t not in base_allowed]
    if disallowed:
        raise ValueError(f"tool(s) not allowed by server config: {', '.join(disallowed)}")

    dedup_tools = tuple(dict.fromkeys(requested_tools))
    _ = workspace  # reserved for future path-existence checks

    return EffectivePolicy(
        version=parsed.version,
        intent=parsed.intent,
        readonly=readonly,
        allowed_tools=dedup_tools,
        read_paths=read_paths,
        write_paths=write_paths,
        deny_paths=deny_paths,
        must_not_change=tuple(parsed.constraints.must_not_change),
        success_checks=tuple(parsed.constraints.success_checks),
        expected_outputs=tuple(parsed.constraints.expected_outputs),
        max_tool_calls=parsed.limits.max_tool_calls,
        max_mutation_bytes=parsed.limits.max_mutation_bytes,
        runtime_roots=runtime_roots,
    )

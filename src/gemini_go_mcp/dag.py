"""DAG parallel execution engine with Subagent Supervisor/Reviewer and allowlisted verification."""
from __future__ import annotations

import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .agent_loop import (
    AgentBudgetExceeded,
    AgentCancelled,
    AgentIncompleteResponse,
    AgentLoopError,
    run_agent,
)
from .config import Config
from .contract import (
    CODING_TOOLS,
    MAX_LIST_ITEMS,
    MAX_TOOL_CALLS_PER_RUN,
    READONLY_TOOLS,
    EffectivePolicy,
    PathPattern,
    TaskContractInput,
    compile_policy,
)
from .journal import MutationJournal
from .models import ResolvedModel, resolve_model
from .provider import (
    ProviderCancelled,
    ProviderContentFiltered,
    ProviderError,
    ProviderOutputTruncated,
)
from .safety import (
    BUILTIN_DENY_PATTERNS,
    pattern_sets_overlap,
    redact_secrets,
    resolve_workspace_path,
    sha256_bytes,
)
from .task_context import TaskContext, render_context

MAX_DAG_NODES = 32
MAX_DAG_CONCURRENCY = 6
MAX_UPSTREAM_HANDOFF_CHARS = 1_800
MAX_VERIFY_OUTPUT_CHARS = 12_000
MAX_SUPERVISOR_REPORT_CHARS = 6_000

_NODE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_VERDICT_RE = re.compile(r"(?im)^\s*(?:\*\*)?VERDICT\s*:\s*(PASS|NEEDS_FIX)(?:\*\*)?\b")

ALLOWED_VERIFY_EXECUTABLES: frozenset[str] = frozenset(
    {
        "pytest",
        "python",
        "python3",
        "uv",
        "npm",
        "pnpm",
        "yarn",
        "npx",
        "vitest",
        "jest",
        "node",
        "tsc",
        "cargo",
        "go",
        "dotnet",
        "mvn",
        "gradle",
        "ctest",
        "ruff",
        "mypy",
        "flake8",
    }
)

ALLOWED_PYTHON_MODULES: frozenset[str] = frozenset(
    {
        "pytest",
        "unittest",
        "compileall",
        "py_compile",
        "mypy",
        "ruff",
        "flake8",
        "doctest",
    }
)

PYTHON_INLINE_FLAGS: frozenset[str] = frozenset({"-c"})
NODE_INLINE_FLAGS: frozenset[str] = frozenset({"-e", "--eval", "-p", "--print"})

_SENSITIVE_ENV_SUFFIXES = (
    "_API_KEY",
    "_SECRET",
    "_TOKEN",
    "_PASSWORD",
    "_PRIVATE_KEY",
)
_SENSITIVE_ENV_EXACT = frozenset(
    {
        "OPENCODE_GO_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "API_KEY",
        "SECRET_KEY",
        "AUTH_TOKEN",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DagNodeInput(_StrictModel):
    id: Annotated[str, Field(min_length=1, max_length=64)]
    task: Annotated[str, Field(min_length=1, max_length=32_000)]
    contract: TaskContractInput
    context: str | TaskContext = ""
    model: str = ""
    readonly: bool = False
    depends_on: list[str] = Field(default_factory=list, max_length=MAX_DAG_NODES)
    max_retries: int = Field(default=1, ge=0, le=2)


class SupervisorConfigInput(_StrictModel):
    enabled: bool = True
    model: str = "deepseek-flash"
    fix_model: str = "deepseek-flash"
    review_task: str = Field(default="", max_length=8_000)
    verify_command: list[str] | None = Field(default=None, max_length=32)
    verify_cwd: str = Field(default="", max_length=256)
    verify_timeout_seconds: int = Field(default=120, ge=5, le=600)
    auto_fix_rounds: int = Field(default=1, ge=0, le=3)
    fast_confirm_on_verify_pass: bool = Field(
        default=True,
        description=(
            "When true, after an auto-fix round passes verify_command (exit=0), restrict the "
            "follow-up Supervisor confirmation read_paths to only the files modified by the fix."
        ),
    )
    extra_read_paths: list[PathPattern] = Field(default_factory=list, max_length=MAX_LIST_ITEMS)
    max_tool_calls: int = Field(default=60, ge=1, le=MAX_TOOL_CALLS_PER_RUN)


class DagSpecInput(_StrictModel):
    version: Literal[1] = Field(default=1, description="DAG specification schema version.")
    goal: str = Field(default="", max_length=2_000)
    shared_context: str = Field(default="", max_length=16_000)
    default_model: str = "deepseek-flash"
    max_concurrency: int = Field(default=3, ge=1, le=MAX_DAG_CONCURRENCY)
    fail_fast: bool = False
    nodes: list[DagNodeInput] = Field(min_length=1, max_length=MAX_DAG_NODES)
    supervisor: SupervisorConfigInput | None = None

    @field_validator("version", mode="before")
    @classmethod
    def _require_int_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("version must be integer 1")
        return value


@dataclass(frozen=True)
class CompiledDagNode:
    id: str
    task: str
    policy: EffectivePolicy
    resolved_model: ResolvedModel
    rendered_context: str
    raw_context: str | TaskContext
    depends_on: tuple[str, ...]
    max_retries: int
    readonly: bool


@dataclass(frozen=True)
class CompiledSupervisor:
    review_model: ResolvedModel
    fix_model: ResolvedModel
    review_policy: EffectivePolicy
    fix_policy: EffectivePolicy | None
    review_task: str
    verify_command: tuple[str, ...] | None
    verify_cwd: Path
    verify_timeout_seconds: int
    auto_fix_rounds: int
    fast_confirm_on_verify_pass: bool = True


@dataclass(frozen=True)
class CompiledDag:
    spec: DagSpecInput
    nodes: dict[str, CompiledDagNode]
    topo_order: tuple[str, ...]
    dependents: dict[str, tuple[str, ...]]
    all_write_paths: tuple[str, ...]
    supervisor: CompiledSupervisor | None


@dataclass
class DagNodeProgress:
    node_id: str
    model: str
    depends_on: tuple[str, ...]
    status: str = "pending"  # pending | running | retrying | completed | failed | skipped | cancelled
    attempts: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    duration_seconds: float | None = None
    error: str = ""
    changed_files: list[str] = field(default_factory=list)


class DagProgressTracker:
    """Thread-safe live snapshot of a running DAG execution."""

    def __init__(self, compiled: CompiledDag) -> None:
        self._lock = threading.Lock()
        self.created_at = time.time()
        self.phase = "workers"  # workers | supervisor | done
        self.nodes: dict[str, DagNodeProgress] = {
            nid: DagNodeProgress(
                node_id=nid,
                model=node.resolved_model.provider_model,
                depends_on=node.depends_on,
            )
            for nid, node in compiled.nodes.items()
        }
        self.supervisor_enabled = compiled.supervisor is not None
        self.supervisor_status = "pending" if compiled.supervisor is not None else "disabled"
        self.supervisor_round = 0
        self.supervisor_verdict = ""

    def update_node(self, node_id: str, **fields: Any) -> None:
        with self._lock:
            rec = self.nodes[node_id]
            for k, v in fields.items():
                setattr(rec, k, v)

    def update_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def update_supervisor(
        self,
        *,
        status: str | None = None,
        round_idx: int | None = None,
        verdict: str | None = None,
    ) -> None:
        with self._lock:
            if status is not None:
                self.supervisor_status = status
            if round_idx is not None:
                self.supervisor_round = round_idx
            if verdict is not None:
                self.supervisor_verdict = verdict

    def snapshot(self, *, verbose: bool = True) -> dict[str, Any]:
        with self._lock:
            counts: dict[str, int] = {
                "pending": 0,
                "running": 0,
                "retrying": 0,
                "completed": 0,
                "failed": 0,
                "skipped": 0,
                "cancelled": 0,
            }
            running_nodes: list[str] = []
            failed_nodes: list[str] = []
            node_map: dict[str, dict[str, Any]] = {}
            for nid, rec in self.nodes.items():
                counts[rec.status] = counts.get(rec.status, 0) + 1
                if rec.status in ("running", "retrying"):
                    running_nodes.append(nid)
                elif rec.status in ("failed", "cancelled"):
                    failed_nodes.append(nid)
                if verbose:
                    entry: dict[str, Any] = {
                        "status": rec.status,
                        "model": rec.model,
                        "attempts": rec.attempts,
                    }
                    if rec.duration_seconds is not None:
                        entry["duration_seconds"] = rec.duration_seconds
                    if rec.changed_files:
                        entry["changed_files"] = list(rec.changed_files)
                    if rec.error:
                        entry["error"] = rec.error
                    node_map[nid] = entry
            snap: dict[str, Any] = {
                "phase": self.phase,
                "elapsed_seconds": round(max(0.0, time.time() - self.created_at), 2),
                "counts": {k: v for k, v in counts.items() if v > 0 or k in ("completed", "running", "pending", "failed")},
                "running_nodes": running_nodes,
                **({"failed_nodes": failed_nodes} if failed_nodes else {}),
                "supervisor": {
                    "enabled": self.supervisor_enabled,
                    "status": self.supervisor_status,
                    "round": self.supervisor_round,
                    **({"verdict": self.supervisor_verdict} if self.supervisor_verdict else {}),
                },
            }
            if verbose:
                snap["nodes"] = node_map
            return snap


def _exe_stem(raw_cmd: str) -> str:
    name = Path(raw_cmd.replace("\\", "/")).name.lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _is_bare_command(raw_cmd: str) -> bool:
    return "/" not in raw_cmd and "\\" not in raw_cmd and ":" not in raw_cmd


def _validate_runtime_args(stem: str, args_tail: list[str]) -> None:
    if stem in ("python", "python3"):
        i = 0
        while i < len(args_tail):
            arg = args_tail[i]
            if arg == "-m":
                if i + 1 >= len(args_tail):
                    raise ValueError("python -m requires a module name in supervisor.verify_command")
                mod = args_tail[i + 1].split(".")[0].lower()
                if mod not in ALLOWED_PYTHON_MODULES:
                    raise ValueError(
                        f"python -m {args_tail[i + 1]!r} is not in the allowed verification modules"
                    )
                # Remaining arguments belong to the allowlisted module (e.g. unittest -p, pytest -c).
                return
            if arg in PYTHON_INLINE_FLAGS or arg.startswith("-c"):
                raise ValueError(
                    f"inline code execution flag {arg!r} is not allowed in supervisor.verify_command"
                )
            if not arg.startswith("-"):
                # Positional script path reached; remaining args belong to the script.
                return
            i += 1
        return

    if stem == "node":
        for arg in args_tail:
            if arg in NODE_INLINE_FLAGS or arg.startswith(("--eval=", "--print=")):
                raise ValueError(
                    f"inline code execution flag {arg!r} is not allowed in supervisor.verify_command"
                )
            if not arg.startswith("-"):
                return
        return

    if stem == "uv":
        if len(args_tail) < 2 or args_tail[0] != "run":
            raise ValueError("uv in supervisor.verify_command only supports 'uv run <allowed-tool> ...'")
        sub_stem = _exe_stem(args_tail[1])
        if sub_stem not in ALLOWED_VERIFY_EXECUTABLES or sub_stem == "uv":
            raise ValueError(
                f"uv run target {args_tail[1]!r} is not in the verification allowlist"
            )
        _validate_runtime_args(sub_stem, args_tail[2:])


def validate_verify_command(
    command: list[str],
    *,
    workspace: Path,
    verify_cwd: str = "",
) -> tuple[tuple[str, ...], Path]:
    """Validate an allowlisted local test/verification command (shell=False only)."""
    if not isinstance(command, list) or not command:
        raise ValueError("supervisor.verify_command must be a non-empty list of strings")
    cleaned: list[str] = []
    for idx, arg in enumerate(command):
        if not isinstance(arg, str) or not arg.strip():
            raise ValueError(f"supervisor.verify_command[{idx}] must be a non-empty string")
        if any(ch in arg for ch in ("\x00", "\r", "\n")):
            raise ValueError(f"supervisor.verify_command[{idx}] contains disallowed control characters")
        cleaned.append(arg)

    if verify_cwd.strip():
        cwd_path, _ = resolve_workspace_path(workspace, verify_cwd.strip(), allow_missing_leaf=True)
    else:
        cwd_path = workspace.resolve()

    exe_raw = cleaned[0]
    stem = _exe_stem(exe_raw)
    if stem not in ALLOWED_VERIFY_EXECUTABLES:
        raise ValueError(
            f"supervisor.verify_command executable {exe_raw!r} is not in the verification allowlist"
        )

    resolved_exe: str
    if _is_bare_command(exe_raw):
        if stem in ("python", "python3") and shutil.which(exe_raw) is None:
            resolved_exe = sys.executable
        else:
            resolved_exe = exe_raw
    else:
        cand = Path(exe_raw)
        if cand.is_absolute():
            cand_res = cand.resolve(strict=False)
            sys_res = Path(sys.executable).resolve(strict=False)
            ws_res = workspace.resolve()
            if os.path.normcase(str(cand_res)) == os.path.normcase(str(sys_res)):
                resolved_exe = str(cand_res)
            else:
                ws_norm = os.path.normcase(str(ws_res))
                c_norm = os.path.normcase(str(cand_res))
                if c_norm == ws_norm or c_norm.startswith(ws_norm + os.sep):
                    resolved_exe = str(cand_res)
                else:
                    raise ValueError(
                        f"absolute verify_command executable outside workspace rejected: {exe_raw!r}"
                    )
        else:
            rel_abs, _ = resolve_workspace_path(workspace, exe_raw, allow_missing_leaf=True)
            resolved_exe = str(rel_abs)

    args_tail = cleaned[1:]
    _validate_runtime_args(stem, args_tail)
    return tuple([resolved_exe, *args_tail]), cwd_path


def _sanitized_verify_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if ku in _SENSITIVE_ENV_EXACT or any(ku.endswith(sfx) for sfx in _SENSITIVE_ENV_SUFFIXES):
            continue
        env[k] = v
    # Prevent stale 1-second-resolution .pyc caches between Round 0 verify and post-fix Round 1 verify.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _truncate_verify_output(text: str, limit: int = MAX_VERIFY_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head_len = limit // 3
    tail_len = limit - head_len - 48
    return (
        text[:head_len]
        + f"\n... [truncated {len(text) - head_len - tail_len} chars] ...\n"
        + text[-tail_len:]
    )


def _run_verify_command(
    command: tuple[str, ...],
    *,
    cwd: Path,
    timeout_seconds: int,
    api_key: str,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    started = time.time()
    if not cwd.is_dir():
        return {
            "command": list(command),
            "cwd": str(cwd),
            "returncode": -1,
            "passed": False,
            "timed_out": False,
            "duration_seconds": 0.0,
            "output": f"ERROR: verify_cwd does not exist: {cwd}",
        }
    try:
        proc = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_sanitized_verify_env(),
        )
    except OSError as exc:
        return {
            "command": list(command),
            "cwd": str(cwd),
            "returncode": -1,
            "passed": False,
            "timed_out": False,
            "duration_seconds": round(time.time() - started, 2),
            "output": redact_secrets(f"ERROR: failed to start verify_command: {exc}", api_key),
        }

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _reader(stream, sink: list[bytes]) -> None:
        if stream is None:
            return
        try:
            sink.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_reader, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_reader, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = started + timeout_seconds
    timed_out = False
    cancelled = False
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if time.time() >= deadline:
            timed_out = True
            break
        time.sleep(0.05)

    if timed_out or cancelled:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    t_out.join(timeout=2)
    t_err.join(timeout=2)
    if cancelled:
        raise AgentCancelled("DAG cancelled during verify_command")

    stdout_text = b"".join(out_chunks).decode("utf-8", "replace")
    stderr_text = b"".join(err_chunks).decode("utf-8", "replace")
    combined = stdout_text
    if stderr_text:
        combined = f"{combined}\n[stderr]\n{stderr_text}" if combined else f"[stderr]\n{stderr_text}"
    if timed_out:
        combined = f"{combined}\n[verify_command timed out after {timeout_seconds}s]".strip()
    combined = _truncate_verify_output(redact_secrets(combined.strip(), api_key))
    rc = proc.returncode if proc.returncode is not None else -1
    return {
        "command": list(command),
        "cwd": str(cwd),
        "returncode": rc,
        "passed": (rc == 0 and not timed_out),
        "timed_out": timed_out,
        "duration_seconds": round(max(0.0, time.time() - started), 2),
        "output": combined,
    }


def compile_dag(dag: DagSpecInput | dict[str, Any], config: Config) -> CompiledDag:
    """Validate DAG topology, compile node policies/models, and prove parallel write disjointness."""
    spec = dag if isinstance(dag, DagSpecInput) else DagSpecInput.model_validate(dag)

    raw_nodes: dict[str, DagNodeInput] = {}
    for item in spec.nodes:
        if not _NODE_ID_RE.match(item.id):
            raise ValueError(f"invalid DAG node id: {item.id!r}")
        if item.id in raw_nodes:
            raise ValueError(f"duplicate DAG node id: {item.id!r}")
        raw_nodes[item.id] = item

    # Validate depends_on references and deduplicate.
    deps_map: dict[str, tuple[str, ...]] = {}
    dependents_list: dict[str, list[str]] = {nid: [] for nid in raw_nodes}
    in_degree: dict[str, int] = {}
    for nid, item in raw_nodes.items():
        dedup_deps: list[str] = []
        seen_deps: set[str] = set()
        for dep in item.depends_on:
            if dep == nid:
                raise ValueError(f"DAG node {nid!r} cannot depend on itself")
            if dep not in raw_nodes:
                raise ValueError(f"DAG node {nid!r} depends on unknown node {dep!r}")
            if dep not in seen_deps:
                seen_deps.add(dep)
                dedup_deps.append(dep)
                dependents_list[dep].append(nid)
        deps_map[nid] = tuple(dedup_deps)
        in_degree[nid] = len(dedup_deps)

    # Kahn's topological sort for cycle detection.
    queue: deque[str] = deque(nid for nid in raw_nodes if in_degree[nid] == 0)
    topo: list[str] = []
    while queue:
        cur = queue.popleft()
        topo.append(cur)
        for nxt in dependents_list[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)

    if len(topo) != len(raw_nodes):
        cyclic = sorted(set(raw_nodes) - set(topo))
        raise ValueError(f"DAG contains a dependency cycle involving: {', '.join(cyclic)}")

    # Compute transitive ancestors for parallel-conflict verification.
    ancestors: dict[str, set[str]] = {}
    for nid in topo:
        anc: set[str] = set(deps_map[nid])
        for dep in deps_map[nid]:
            anc.update(ancestors[dep])
        ancestors[nid] = anc

    has_coding = any(not raw_nodes[nid].readonly for nid in topo)
    if has_coding:
        config.ensure_mutation_boundary()

    compiled_nodes: dict[str, CompiledDagNode] = {}
    all_write_paths_list: list[str] = []
    all_read_paths_list: list[str] = []
    coding_extra_denies: list[set[str]] = []

    for nid in topo:
        item = raw_nodes[nid]
        policy = compile_policy(
            item.contract,
            readonly=item.readonly,
            workspace=config.workspace,
            allowed_server_tools=config.allowed_tools,
            runtime_roots=config.runtime_roots,
        )
        # Coding nodes with Read permission should always be able to inspect files
        # they are explicitly authorized to write/edit (deny_paths still override).
        if not item.readonly and "Read" in policy.allowed_tools and policy.write_paths:
            merged_reads = tuple(dict.fromkeys((*policy.read_paths, *policy.write_paths)))
            if merged_reads != policy.read_paths:
                policy = replace(policy, read_paths=merged_reads)
        resolved = resolve_model(
            item.model.strip() or spec.default_model,
            default_model=config.default_model,
            profiles=config.models,
            allow_direct_model_ids=config.allow_direct_model_ids,
            allowed_prefixes=config.allowed_model_prefixes,
        )
        # Render TaskContext immediately if possible; allow deferral only if a *.context.json
        # is authored by an upstream node in this DAG.
        rendered_ctx = ""
        if isinstance(item.context, TaskContext):
            upstream_writes = tuple(
                p for anc_id in ancestors[nid] for p in compiled_nodes[anc_id].policy.write_paths
            )
            context_files = [
                p for p in policy.read_paths if p.lower().endswith(".context.json")
            ]
            deferred = (
                bool(item.context.keys)
                and bool(context_files)
                and pattern_sets_overlap(context_files, upstream_writes)
            )
            if not deferred:
                rendered_ctx = render_context(item.context, policy, config.workspace)
        else:
            rendered_ctx = item.context

        compiled_nodes[nid] = CompiledDagNode(
            id=nid,
            task=item.task,
            policy=policy,
            resolved_model=resolved,
            rendered_context=rendered_ctx,
            raw_context=item.context,
            depends_on=deps_map[nid],
            max_retries=item.max_retries,
            readonly=item.readonly,
        )
        all_read_paths_list.extend(policy.read_paths)
        all_write_paths_list.extend(policy.write_paths)
        if not item.readonly:
            extra_deny = set(policy.deny_paths) - set(BUILTIN_DENY_PATTERNS)
            coding_extra_denies.append(extra_deny)

    # Verify all potentially parallel coding nodes have provably disjoint write_paths.
    for i, id_a in enumerate(topo):
        node_a = compiled_nodes[id_a]
        if not node_a.policy.write_paths:
            continue
        for id_b in topo[i + 1 :]:
            node_b = compiled_nodes[id_b]
            if not node_b.policy.write_paths:
                continue
            if id_a in ancestors[id_b] or id_b in ancestors[id_a]:
                continue
            if pattern_sets_overlap(node_a.policy.write_paths, node_b.policy.write_paths):
                raise ValueError(
                    f"parallel DAG nodes {id_a!r} and {id_b!r} have overlapping write_paths "
                    f"({list(node_a.policy.write_paths)} vs {list(node_b.policy.write_paths)}); "
                    "narrow write_paths or add a depends_on edge"
                )

    all_write_paths = tuple(dict.fromkeys(all_write_paths_list))

    # Compile optional Supervisor configuration.
    compiled_sup: CompiledSupervisor | None = None
    if spec.supervisor is not None and spec.supervisor.enabled:
        sup = spec.supervisor
        sup_review_model = resolve_model(
            sup.model,
            default_model=config.default_model,
            profiles=config.models,
            allow_direct_model_ids=config.allow_direct_model_ids,
            allowed_prefixes=config.allowed_model_prefixes,
        )
        sup_fix_model = resolve_model(
            sup.fix_model,
            default_model=config.default_model,
            profiles=config.models,
            allow_direct_model_ids=config.allow_direct_model_ids,
            allowed_prefixes=config.allowed_model_prefixes,
        )
        verify_cmd: tuple[str, ...] | None = None
        verify_cwd = config.workspace.resolve()
        if sup.verify_command is not None:
            verify_cmd, verify_cwd = validate_verify_command(
                sup.verify_command,
                workspace=config.workspace,
                verify_cwd=sup.verify_cwd,
            )

        sup_read_paths = list(
            dict.fromkeys((*all_read_paths_list, *all_write_paths, *sup.extra_read_paths))
        ) or ["**/*"]
        shared_extra_deny: list[str] = []
        if coding_extra_denies:
            shared_extra_deny = sorted(set.intersection(*coding_extra_denies))

        review_policy = compile_policy(
            {
                "version": 1,
                "intent": "review",
                "permissions": {
                    "tools": [t for t in READONLY_TOOLS if t in config.allowed_tools],
                    "read_paths": sup_read_paths[:MAX_LIST_ITEMS],
                    "write_paths": [],
                    "deny_paths": shared_extra_deny,
                },
                "limits": {"max_tool_calls": sup.max_tool_calls},
            },
            readonly=True,
            workspace=config.workspace,
            allowed_server_tools=config.allowed_tools,
            runtime_roots=config.runtime_roots,
        )

        fix_policy: EffectivePolicy | None = None
        if sup.auto_fix_rounds > 0 and all_write_paths:
            fix_policy = compile_policy(
                {
                    "version": 1,
                    "intent": "implement",
                    "permissions": {
                        "tools": [t for t in CODING_TOOLS if t in config.allowed_tools],
                        "read_paths": sup_read_paths[:MAX_LIST_ITEMS],
                        "write_paths": list(all_write_paths)[:MAX_LIST_ITEMS],
                        "deny_paths": shared_extra_deny,
                    },
                    "limits": {"max_tool_calls": sup.max_tool_calls},
                },
                readonly=False,
                workspace=config.workspace,
                allowed_server_tools=config.allowed_tools,
                runtime_roots=config.runtime_roots,
            )

        compiled_sup = CompiledSupervisor(
            review_model=sup_review_model,
            fix_model=sup_fix_model,
            review_policy=review_policy,
            fix_policy=fix_policy,
            review_task=sup.review_task.strip(),
            verify_command=verify_cmd,
            verify_cwd=verify_cwd,
            verify_timeout_seconds=sup.verify_timeout_seconds,
            auto_fix_rounds=sup.auto_fix_rounds,
            fast_confirm_on_verify_pass=sup.fast_confirm_on_verify_pass,
        )

    return CompiledDag(
        spec=spec,
        nodes=compiled_nodes,
        topo_order=tuple(topo),
        dependents={k: tuple(v) for k, v in dependents_list.items()},
        all_write_paths=all_write_paths,
        supervisor=compiled_sup,
    )


def _trim(text: str, limit: int) -> str:
    clean = text.strip()
    if len(clean) <= limit:
        return clean
    return clean[: limit - 20].rstrip() + "\n... [truncated]"


def _build_node_prompt(
    compiled: CompiledDag,
    node: CompiledDagNode,
    completed_results: dict[str, dict[str, Any]],
    workspace: Path,
) -> str:
    parts: list[str] = []
    if compiled.spec.goal.strip():
        parts.append(f"# DAG goal\n{compiled.spec.goal.strip()}")
    parts.append(f"# Node task ({node.id})\n{node.task.strip()}")
    if compiled.spec.shared_context.strip():
        parts.append(f"# Shared DAG context\n{compiled.spec.shared_context.strip()}")

    node_ctx = node.rendered_context
    if not node_ctx and isinstance(node.raw_context, TaskContext):
        node_ctx = render_context(node.raw_context, node.policy, workspace)
    if node_ctx.strip():
        parts.append(f"# Node context\n{node_ctx.strip()}")

    if node.depends_on:
        handoff_lines: list[str] = []
        for dep_id in node.depends_on:
            dep_res = completed_results.get(dep_id)
            if not dep_res:
                continue
            files = [
                f"{item.get('path')} ({item.get('status')})"
                for item in (dep_res.get("workspace_evidence") or [])
            ]
            file_str = ", ".join(files) if files else "(no file mutations)"
            summary = _trim(str(dep_res.get("final_message") or ""), MAX_UPSTREAM_HANDOFF_CHARS)
            handoff_lines.append(f"## Upstream node `{dep_id}`\nChanged files: {file_str}\n{summary}")
        if handoff_lines:
            parts.append("# Upstream node handoffs\n" + "\n\n".join(handoff_lines))

    return "\n\n".join(parts)


def _is_retryable_node_error(exc: Exception) -> bool:
    if isinstance(exc, (AgentCancelled, ProviderCancelled, ProviderContentFiltered, AgentBudgetExceeded)):
        return False
    return isinstance(exc, (ProviderError, ProviderOutputTruncated, AgentIncompleteResponse))


def _committed_records_since(
    journal: MutationJournal | None,
    workspace: Path,
    policy: EffectivePolicy,
    since_ts: float,
) -> list[dict[str, Any]]:
    if journal is None or policy.readonly:
        return []
    records: list[dict[str, Any]] = []
    try:
        entries = journal.query(workspace)
    except Exception:
        return []
    for item in entries:
        ts = float(item.get("timestamp") or 0.0)
        rel = str(item.get("path") or "")
        if ts >= since_ts - 0.5 and rel and policy.check_write(rel) is None:
            records.append(item)
    return records


def _committed_files_since(
    journal: MutationJournal | None,
    workspace: Path,
    policy: EffectivePolicy,
    since_ts: float,
) -> list[str]:
    committed: list[str] = []
    for item in _committed_records_since(journal, workspace, policy, since_ts):
        rel = str(item.get("path") or "")
        if item.get("readback_state") == "committed_verified" and rel not in committed:
            committed.append(rel)
    return committed


def _parse_supervisor_verdict(text: str) -> str:
    match = _VERDICT_RE.search(text or "")
    if not match:
        return "UNKNOWN"
    return match.group(1).upper()


def _build_supervisor_review_prompt(
    compiled: CompiledDag,
    node_outcomes: dict[str, dict[str, Any]],
    verify_result: dict[str, Any] | None,
    prior_rounds: list[dict[str, Any]],
    round_idx: int,
) -> str:
    lines: list[str] = [
        "You are the read-only Supervisor Reviewer for a completed DAG delegation.",
        "Inspect the produced files as needed, check cross-module interfaces/imports and contract requirements, "
        "and diagnose any test or worker failures.",
        "",
        "Start your final answer with ONE exact header line:",
        "VERDICT: PASS",
        "or",
        "VERDICT: NEEDS_FIX",
        "",
        "Follow with concise bullet points covering verified checks and (if NEEDS_FIX) exact file paths, "
        "root causes, and concrete fix instructions.",
    ]
    if compiled.spec.goal.strip():
        lines.append(f"\n# DAG goal\n{compiled.spec.goal.strip()}")
    if compiled.spec.shared_context.strip():
        lines.append(f"\n# Shared DAG context\n{compiled.spec.shared_context.strip()}")
    if compiled.supervisor and compiled.supervisor.review_task:
        lines.append(f"\n# Review criteria\n{compiled.supervisor.review_task}")

    node_lines: list[str] = []
    for nid in compiled.topo_order:
        out = node_outcomes.get(nid) or {}
        st = out.get("status", "unknown")
        res = out.get("result") or {}
        files = [f.get("path", "") for f in (res.get("workspace_evidence") or []) if f.get("path")]
        file_str = ", ".join(files) if files else "(none)"
        if st == "completed":
            msg = _trim(str(res.get("final_message") or ""), 800)
            node_lines.append(f"- `{nid}` [completed] files: {file_str}\n  summary: {msg}")
        else:
            node_lines.append(f"- `{nid}` [{st}] error: {out.get('error', '')}")
    lines.append("\n# DAG worker outcomes\n" + "\n".join(node_lines))

    if prior_rounds:
        prev = prior_rounds[-1]
        fix = prev.get("fix") or {}
        fix_files = [f.get("path", "") for f in (fix.get("workspace_evidence") or []) if f.get("path")]
        lines.append(
            f"\n# Previous supervisor round ({round_idx - 1})\n"
            f"Previous verdict: {prev.get('effective_verdict')}\n"
            f"Auto-fix touched: {', '.join(fix_files) or '(none)'}\n"
            f"Auto-fix summary: {_trim(str(fix.get('final_message') or ''), 1200)}"
        )

    if verify_result is not None:
        lines.append(
            f"\n# Local verification command result\n"
            f"Command: {' '.join(verify_result['command'])}\n"
            f"Exit code: {verify_result['returncode']} (passed={verify_result['passed']}, "
            f"{verify_result['duration_seconds']}s)\n"
            f"Output:\n```\n{verify_result['output'] or '(no output)'}\n```"
        )

    return "\n".join(lines)


def _build_fast_confirm_prompt(
    compiled: CompiledDag,
    verify_result: dict[str, Any],
    prev_round: dict[str, Any],
    fix_files: list[str],
    round_idx: int,
) -> str:
    fix = prev_round.get("fix") or {}
    lines: list[str] = [
        f"You are the read-only Supervisor Reviewer performing a FAST post-fix confirmation (round {round_idx}).",
        "Round 0 already audited the full codebase and dispatched a targeted auto-fix.",
        "The local verification command NOW PASSES (exit=0).",
        "",
        f"Inspect ONLY the file(s) modified by the auto-fix ({', '.join(fix_files) or '(none)'}) to confirm "
        "the fix is clean and did not weaken tests or violate the contract. Do NOT re-read untouched files.",
        "",
        "Start your response with ONE exact header line:",
        "VERDICT: PASS",
        "or",
        "VERDICT: NEEDS_FIX",
        "",
        "Keep the summary concise (<= 8 bullet points).",
    ]
    if compiled.spec.goal.strip():
        lines.append(f"\n# DAG goal\n{compiled.spec.goal.strip()}")
    lines.append(
        f"\n# Auto-fix summary (round {round_idx - 1})\n"
        f"Previous verdict: {prev_round.get('effective_verdict')}\n"
        f"Modified files: {', '.join(fix_files) or '(none)'}\n"
        f"Fix summary: {_trim(str(fix.get('final_message') or ''), 1200)}"
    )
    lines.append(
        f"\n# Passing local verification command\n"
        f"Command: {' '.join(verify_result['command'])}\n"
        f"Exit code: {verify_result['returncode']} (passed={verify_result['passed']}, "
        f"{verify_result['duration_seconds']}s)\n"
        f"Output:\n```\n{_trim(str(verify_result.get('output') or '(no output)'), 2500)}\n```"
    )
    return "\n".join(lines)


def _build_supervisor_fix_prompt(
    compiled: CompiledDag,
    review_message: str,
    verify_result: dict[str, Any] | None,
    round_idx: int,
) -> str:
    parts: list[str] = [
        f"# Targeted Supervisor Auto-Fix (round {round_idx + 1})",
        "Fix every blocking defect reported by the Supervisor Reviewer and local verification command below.",
        "Make minimal, surgical edits within your allowed write_paths. Use Edit for existing files and Write only for missing new files.",
    ]
    if compiled.spec.goal.strip():
        parts.append(f"# DAG goal\n{compiled.spec.goal.strip()}")
    if compiled.spec.shared_context.strip():
        parts.append(f"# Shared DAG context\n{compiled.spec.shared_context.strip()}")
    parts.append(f"# Supervisor diagnosis\n{_trim(review_message, MAX_SUPERVISOR_REPORT_CHARS)}")
    if verify_result is not None and not verify_result.get("passed"):
        parts.append(
            f"# Failing verification output (exit={verify_result['returncode']})\n"
            f"Command: {' '.join(verify_result['command'])}\n"
            f"```\n{verify_result['output'] or '(no output)'}\n```"
        )
    return "\n\n".join(parts)


def _sum_tokens(results: list[dict[str, Any]]) -> dict[str, int]:
    prompt = 0
    completion = 0
    total = 0
    cache_hit = 0
    for res in results:
        tok = res.get("tokens") or {}
        prompt += int(tok.get("prompt") or 0)
        completion += int(tok.get("completion") or 0)
        total += int(tok.get("total") or 0)
        cache_hit += int(tok.get("cache_hit") or 0)
    out = {"prompt": prompt, "completion": completion, "total": total}
    if cache_hit > 0:
        out["cache_hit"] = cache_hit
    return out


def _aggregate_workspace_evidence(
    workspace: Path,
    all_mutations: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Re-verify final SHA-256 readback for the latest mutation on each file across the DAG."""
    latest_by_path: dict[str, dict[str, Any]] = {}
    tx_ids: list[str] = []
    seen_tx: set[str] = set()
    for mut in all_mutations:
        tid = str(mut.get("transaction_id") or "")
        if tid and tid not in seen_tx:
            seen_tx.add(tid)
            tx_ids.append(tid)
        rel = str(mut.get("path") or "")
        if rel:
            latest_by_path[rel] = mut

    changed_files: list[dict[str, Any]] = []
    for rel, mut in latest_by_path.items():
        status = str(mut.get("status") or "unknown")
        if status != "committed":
            changed_files.append(
                {
                    "path": rel,
                    "status": status,
                    "readback": "failed",
                    "warning": str(mut.get("warning") or ""),
                }
            )
            continue
        try:
            abs_path, _ = resolve_workspace_path(workspace, rel)
            actual_sha = sha256_bytes(abs_path.read_bytes()) if abs_path.is_file() else None
        except Exception as exc:
            changed_files.append(
                {
                    "path": rel,
                    "status": "committed",
                    "readback": "error",
                    "warning": str(exc),
                }
            )
            continue
        matched = actual_sha == mut.get("after_sha256")
        changed_files.append(
            {
                "path": rel,
                "status": "committed",
                "readback": "matched" if matched else "mismatch",
                "sha256": actual_sha,
                **({"warning": "post-DAG readback SHA-256 mismatch"} if not matched else {}),
            }
        )
    return changed_files, tx_ids


def run_dag(
    compiled: CompiledDag,
    config: Config,
    *,
    base_session_id: str,
    journal: MutationJournal | None = None,
    cancel_event: threading.Event | None = None,
    tracker: DagProgressTracker | None = None,
) -> dict[str, Any]:
    """Execute a compiled DAG concurrently with upstream handoff injection and optional Supervisor."""
    dag_started = time.time()
    progress = tracker or DagProgressTracker(compiled)
    node_states: dict[str, str] = {nid: "pending" for nid in compiled.topo_order}
    node_outcomes: dict[str, dict[str, Any]] = {}
    completed_results: dict[str, dict[str, Any]] = {}
    ordered_mutations: list[dict[str, Any]] = []
    policy_violations: list[str] = []

    def _run_one_node(
        node: CompiledDagNode,
        dep_results: dict[str, dict[str, Any]],
    ) -> tuple[str, int, dict[str, Any] | None, str, list[dict[str, Any]]]:
        node_start = time.time()
        base_prompt = _build_node_prompt(compiled, node, dep_results, config.workspace)
        last_err = ""
        for attempt in range(node.max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                extra_muts = _committed_records_since(journal, config.workspace, node.policy, node_start)
                return "cancelled", attempt, None, "DAG cancelled", extra_muts
            progress.update_node(
                node.id,
                status="running" if attempt == 0 else "retrying",
                attempts=attempt + 1,
                started_at=node_start,
            )
            prompt = base_prompt
            if attempt > 0:
                committed = _committed_files_since(journal, config.workspace, node.policy, node_start)
                recovery_note = f"\n\n# Retry recovery notice (attempt {attempt + 1})\nPrevious attempt failed: {last_err}"
                if committed:
                    recovery_note += (
                        "\nFiles already committed on disk during the previous attempt: "
                        + ", ".join(committed)
                        + ". Read them first and use Edit (not Write) if changes are needed; create only missing files."
                    )
                prompt = base_prompt + recovery_note
            node_session = f"{base_session_id}:node:{node.id}"
            try:
                res = run_agent(
                    prompt,
                    config,
                    node.policy,
                    node.resolved_model,
                    session_id=node_session,
                    journal=journal,
                    cancel_event=cancel_event,
                )
            except (AgentCancelled, ProviderCancelled) as exc:
                extra_muts = _committed_records_since(journal, config.workspace, node.policy, node_start)
                return "cancelled", attempt + 1, None, str(exc), extra_muts
            except Exception as exc:
                last_err = redact_secrets(str(exc), config.api_key)
                if attempt < node.max_retries and _is_retryable_node_error(exc):
                    backoff = min(4.0, 1.0 * (attempt + 1))
                    if cancel_event is not None:
                        if cancel_event.wait(backoff):
                            extra_muts = _committed_records_since(
                                journal, config.workspace, node.policy, node_start
                            )
                            return "cancelled", attempt + 1, None, "DAG cancelled", extra_muts
                    else:
                        time.sleep(backoff)
                    continue
                extra_muts = _committed_records_since(journal, config.workspace, node.policy, node_start)
                return "failed", attempt + 1, None, last_err, extra_muts
            else:
                extra_muts = (
                    _committed_records_since(journal, config.workspace, node.policy, node_start)
                    if attempt > 0
                    else []
                )
                return "completed", attempt + 1, res, "", extra_muts
        extra_muts = _committed_records_since(journal, config.workspace, node.policy, node_start)
        return "failed", node.max_retries + 1, None, last_err or "node execution failed", extra_muts

    workers_started = time.time()
    fail_fast_triggered = False
    cancelled = False

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=compiled.spec.max_concurrency,
        thread_name_prefix="gemini-go-dag",
    ) as pool:
        in_flight: dict[concurrent.futures.Future, tuple[str, float]] = {}

        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                for nid, st in list(node_states.items()):
                    if st == "pending":
                        node_states[nid] = "cancelled"
                        node_outcomes[nid] = {"node_id": nid, "status": "cancelled", "attempts": 0, "error": "DAG cancelled"}
                        progress.update_node(nid, status="cancelled", error="DAG cancelled")
                if not in_flight:
                    break
            else:
                # Cascade skipped status to dependents of failed/skipped/cancelled nodes.
                changed = True
                while changed:
                    changed = False
                    for nid in compiled.topo_order:
                        if node_states[nid] != "pending":
                            continue
                        if fail_fast_triggered:
                            node_states[nid] = "skipped"
                            node_outcomes[nid] = {
                                "node_id": nid,
                                "status": "skipped",
                                "attempts": 0,
                                "error": "fail_fast_aborted",
                            }
                            progress.update_node(nid, status="skipped", error="fail_fast_aborted")
                            changed = True
                            continue
                        bad_deps = [
                            d
                            for d in compiled.nodes[nid].depends_on
                            if node_states[d] in ("failed", "skipped", "cancelled")
                        ]
                        if bad_deps:
                            reason = f"upstream_failed: {', '.join(bad_deps)}"
                            node_states[nid] = "skipped"
                            node_outcomes[nid] = {
                                "node_id": nid,
                                "status": "skipped",
                                "attempts": 0,
                                "error": reason,
                            }
                            progress.update_node(nid, status="skipped", error=reason)
                            changed = True

                # Dispatch ready nodes up to max_concurrency.
                for nid in compiled.topo_order:
                    if len(in_flight) >= compiled.spec.max_concurrency:
                        break
                    if node_states[nid] != "pending":
                        continue
                    if all(node_states[d] == "completed" for d in compiled.nodes[nid].depends_on):
                        node_states[nid] = "running"
                        dep_snapshot = {
                            d: completed_results[d]
                            for d in compiled.nodes[nid].depends_on
                            if d in completed_results
                        }
                        fut = pool.submit(_run_one_node, compiled.nodes[nid], dep_snapshot)
                        in_flight[fut] = (nid, time.time())

                if not in_flight:
                    break

            done, _ = concurrent.futures.wait(
                in_flight.keys(),
                timeout=0.1,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done:
                nid, submitted_at = in_flight.pop(fut)
                finished_at = time.time()
                elapsed = round(max(0.0, finished_at - submitted_at), 2)
                try:
                    status, attempts, res, err, extra_muts = fut.result()
                except Exception as exc:
                    status, attempts, res, err, extra_muts = (
                        "failed",
                        1,
                        None,
                        redact_secrets(str(exc), config.api_key),
                        [],
                    )

                node_states[nid] = status
                if extra_muts:
                    ordered_mutations.extend(extra_muts)
                if status == "completed" and res is not None:
                    completed_results[nid] = res
                    ordered_mutations.extend(res.get("mutations") or [])
                    policy_violations.extend(
                        f"{nid}: {v}" for v in (res.get("policy_violations") or [])
                    )
                    changed_paths = list(
                        dict.fromkeys(
                            [
                                *(str(m.get("path")) for m in extra_muts if m.get("path")),
                                *(
                                    str(item.get("path"))
                                    for item in (res.get("workspace_evidence") or [])
                                    if item.get("path")
                                ),
                            ]
                        )
                    )
                    node_outcomes[nid] = {
                        "node_id": nid,
                        "status": "completed",
                        "attempts": attempts,
                        "duration_seconds": elapsed,
                        "model": res.get("model") or {},
                        "turns_used": res.get("turns_used", 0),
                        "tool_calls": res.get("tool_calls", 0),
                        "tokens": res.get("tokens") or {},
                        "changed_files": changed_paths,
                        "result": res,
                    }
                    progress.update_node(
                        nid,
                        status="completed",
                        attempts=attempts,
                        finished_at=finished_at,
                        duration_seconds=elapsed,
                        changed_files=changed_paths,
                    )
                else:
                    if status == "failed" and compiled.spec.fail_fast:
                        fail_fast_triggered = True
                    if status == "cancelled":
                        cancelled = True
                    node_outcomes[nid] = {
                        "node_id": nid,
                        "status": status,
                        "attempts": attempts,
                        "duration_seconds": elapsed,
                        "model": {
                            "profile": compiled.nodes[nid].resolved_model.profile,
                            "provider_model": compiled.nodes[nid].resolved_model.provider_model,
                        },
                        "error": err,
                    }
                    progress.update_node(
                        nid,
                        status=status,
                        attempts=attempts,
                        finished_at=finished_at,
                        duration_seconds=elapsed,
                        error=err,
                    )

    worker_wall_seconds = round(max(0.0, time.time() - workers_started), 2)

    # Supervisor phase: verify_command + read-only DeepSeek review + optional bounded auto-fix loop.
    supervisor_report: dict[str, Any] | None = None
    supervisor_agent_results: list[dict[str, Any]] = []
    if compiled.supervisor is not None and not cancelled and not (cancel_event is not None and cancel_event.is_set()):
        sup = compiled.supervisor
        progress.update_phase("supervisor")
        sup_started = time.time()
        rounds: list[dict[str, Any]] = []
        final_verdict = "UNKNOWN"
        sup_status = "running"
        sup_error = ""
        auto_fix_rounds_used = 0
        any_worker_failed = any(node_states[nid] != "completed" for nid in compiled.topo_order)

        for round_idx in range(sup.auto_fix_rounds + 1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                sup_status = "cancelled"
                break

            verify_res: dict[str, Any] | None = None
            if sup.verify_command is not None:
                progress.update_supervisor(status="verifying", round_idx=round_idx)
                try:
                    verify_res = _run_verify_command(
                        sup.verify_command,
                        cwd=sup.verify_cwd,
                        timeout_seconds=sup.verify_timeout_seconds,
                        api_key=config.api_key,
                        cancel_event=cancel_event,
                    )
                except AgentCancelled:
                    cancelled = True
                    sup_status = "cancelled"
                    break

            progress.update_supervisor(status="reviewing", round_idx=round_idx)
            fast_confirm = False
            active_review_policy = sup.review_policy
            if (
                round_idx > 0
                and sup.fast_confirm_on_verify_pass
                and verify_res is not None
                and verify_res.get("passed")
                and rounds
            ):
                prev_fix = rounds[-1].get("fix") or {}
                fix_files = list(
                    dict.fromkeys(
                        str(item.get("path"))
                        for item in (prev_fix.get("workspace_evidence") or [])
                        if item.get("path")
                    )
                )
                fast_confirm = True
                review_prompt = _build_fast_confirm_prompt(
                    compiled, verify_res, rounds[-1], fix_files, round_idx
                )
                if fix_files:
                    active_review_policy = replace(
                        sup.review_policy,
                        read_paths=tuple(fix_files),
                        max_tool_calls=min(sup.review_policy.max_tool_calls, 8),
                    )
            else:
                review_prompt = _build_supervisor_review_prompt(
                    compiled, node_outcomes, verify_res, rounds, round_idx
                )
            try:
                review_res = run_agent(
                    review_prompt,
                    config,
                    active_review_policy,
                    sup.review_model,
                    session_id=f"{base_session_id}:supervisor:r{round_idx}",
                    journal=None,
                    cancel_event=cancel_event,
                )
            except (AgentCancelled, ProviderCancelled):
                cancelled = True
                sup_status = "cancelled"
                break
            except Exception as exc:
                sup_error = redact_secrets(str(exc), config.api_key)
                sup_status = "error"
                final_verdict = "NEEDS_FIX" if (verify_res and not verify_res["passed"]) else "UNKNOWN"
                rounds.append(
                    {
                        "round": round_idx,
                        "verify": verify_res,
                        "review_error": sup_error,
                        "effective_verdict": final_verdict,
                    }
                )
                break

            supervisor_agent_results.append(review_res)
            policy_violations.extend(
                f"supervisor_r{round_idx}: {v}" for v in (review_res.get("policy_violations") or [])
            )
            parsed_verdict = _parse_supervisor_verdict(str(review_res.get("final_message") or ""))
            if verify_res is not None and not verify_res["passed"]:
                effective_verdict = "NEEDS_FIX"
            elif parsed_verdict in ("PASS", "NEEDS_FIX"):
                effective_verdict = parsed_verdict
            else:
                effective_verdict = "NEEDS_FIX" if (any_worker_failed and round_idx == 0) else "NEEDS_REVIEW"

            round_entry: dict[str, Any] = {
                "round": round_idx,
                "verify": verify_res,
                "fast_confirm": fast_confirm,
                "parsed_verdict": parsed_verdict,
                "effective_verdict": effective_verdict,
                "review_message": str(review_res.get("final_message") or ""),
                "review_model": review_res.get("model") or {},
                "review_tokens": review_res.get("tokens") or {},
                "review_duration_seconds": review_res.get("duration_seconds", 0.0),
            }
            rounds.append(round_entry)
            final_verdict = effective_verdict
            progress.update_supervisor(verdict=effective_verdict, round_idx=round_idx)

            if effective_verdict == "PASS":
                sup_status = "passed"
                progress.update_supervisor(status="passed", round_idx=round_idx, verdict="PASS")
                break

            if (
                effective_verdict == "NEEDS_FIX"
                and round_idx < sup.auto_fix_rounds
                and sup.fix_policy is not None
            ):
                progress.update_supervisor(status="fixing", round_idx=round_idx)
                fix_prompt = _build_supervisor_fix_prompt(
                    compiled,
                    str(review_res.get("final_message") or ""),
                    verify_res,
                    round_idx,
                )
                try:
                    fix_res = run_agent(
                        fix_prompt,
                        config,
                        sup.fix_policy,
                        sup.fix_model,
                        session_id=f"{base_session_id}:fix:r{round_idx}",
                        journal=journal,
                        cancel_event=cancel_event,
                    )
                except (AgentCancelled, ProviderCancelled):
                    cancelled = True
                    sup_status = "cancelled"
                    break
                except Exception as exc:
                    round_entry["fix_error"] = redact_secrets(str(exc), config.api_key)
                    sup_status = "needs_fix"
                    progress.update_supervisor(status="needs_fix", round_idx=round_idx)
                    break

                auto_fix_rounds_used += 1
                supervisor_agent_results.append(fix_res)
                ordered_mutations.extend(fix_res.get("mutations") or [])
                policy_violations.extend(
                    f"supervisor_fix_r{round_idx}: {v}"
                    for v in (fix_res.get("policy_violations") or [])
                )
                round_entry["fix"] = {
                    "model": fix_res.get("model") or {},
                    "duration_seconds": fix_res.get("duration_seconds", 0.0),
                    "tokens": fix_res.get("tokens") or {},
                    "turns_used": fix_res.get("turns_used", 0),
                    "tool_calls": fix_res.get("tool_calls", 0),
                    "final_message": str(fix_res.get("final_message") or ""),
                    "workspace_evidence": fix_res.get("workspace_evidence") or [],
                }
                continue

            sup_status = "needs_fix" if effective_verdict == "NEEDS_FIX" else "needs_review"
            progress.update_supervisor(status=sup_status, round_idx=round_idx, verdict=effective_verdict)
            break

        last_round = rounds[-1] if rounds else {}
        supervisor_report = {
            "enabled": True,
            "status": sup_status,
            "verdict": final_verdict,
            "auto_fix_rounds_used": auto_fix_rounds_used,
            "duration_seconds": round(max(0.0, time.time() - sup_started), 2),
            "review_model": {
                "profile": sup.review_model.profile,
                "provider_model": sup.review_model.provider_model,
            },
            "last_verify": last_round.get("verify"),
            "final_review": last_round.get("review_message", ""),
            "rounds": rounds,
            **({"error": sup_error} if sup_error else {}),
        }

    progress.update_phase("done")
    wall_seconds = round(max(0.0, time.time() - dag_started), 2)

    worker_results = [
        node_outcomes[nid]["result"]
        for nid in compiled.topo_order
        if node_outcomes.get(nid, {}).get("status") == "completed" and node_outcomes[nid].get("result")
    ]
    worker_compute_seconds = round(
        sum(float(node_outcomes.get(nid, {}).get("duration_seconds") or 0.0) for nid in compiled.topo_order),
        2,
    )
    parallel_speedup = (
        round(worker_compute_seconds / worker_wall_seconds, 2) if worker_wall_seconds > 0 else 1.0
    )

    worker_tokens = _sum_tokens(worker_results)
    supervisor_tokens = _sum_tokens(supervisor_agent_results)
    total_tokens = _sum_tokens([*worker_results, *supervisor_agent_results])
    total_turns = sum(int(r.get("turns_used") or 0) for r in (*worker_results, *supervisor_agent_results))
    total_tool_calls = sum(int(r.get("tool_calls") or 0) for r in (*worker_results, *supervisor_agent_results))

    changed_files, transaction_ids = _aggregate_workspace_evidence(config.workspace, ordered_mutations)
    all_readback_ok = all(
        f.get("status") == "committed" and f.get("readback") == "matched" and not f.get("warning")
        for f in changed_files
    )

    completed_count = sum(1 for nid in compiled.topo_order if node_states[nid] == "completed")
    failed_count = sum(1 for nid in compiled.topo_order if node_states[nid] == "failed")
    skipped_count = sum(1 for nid in compiled.topo_order if node_states[nid] == "skipped")

    sup_passed = supervisor_report is None or supervisor_report.get("status") == "passed"
    if cancelled:
        overall_status = "cancelled"
    elif completed_count == 0 and not (supervisor_report and supervisor_report.get("status") == "passed"):
        overall_status = "failed"
    elif (failed_count > 0 or skipped_count > 0) and not (
        supervisor_report and supervisor_report.get("status") == "passed"
    ):
        overall_status = "partial_failure"
    elif not sup_passed or policy_violations or not all_readback_ok:
        overall_status = "needs_review"
    else:
        overall_status = "completed"

    # Build lightweight serializable per-node summaries (strip bulky raw messages/contracts).
    node_summaries: list[dict[str, Any]] = []
    for nid in compiled.topo_order:
        out = node_outcomes[nid]
        res = out.get("result") or {}
        entry: dict[str, Any] = {
            "id": nid,
            "status": out["status"],
            "depends_on": list(compiled.nodes[nid].depends_on),
            "model": out.get("model") or {},
            "attempts": out.get("attempts", 0),
            "duration_seconds": out.get("duration_seconds", 0.0),
        }
        if out["status"] == "completed":
            entry["turns_used"] = out.get("turns_used", 0)
            entry["tool_calls"] = out.get("tool_calls", 0)
            entry["tokens"] = out.get("tokens") or {}
            entry["changed_files"] = list(out.get("changed_files") or [])
            entry["summary"] = _trim(str(res.get("final_message") or ""), 600)
        elif out.get("error"):
            entry["error"] = out["error"]
        node_summaries.append(entry)

    return {
        "status": overall_status,
        "goal": compiled.spec.goal,
        "session_id": base_session_id,
        "node_count": len(compiled.topo_order),
        "max_concurrency": compiled.spec.max_concurrency,
        "counts": {
            "completed": completed_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "cancelled": sum(1 for nid in compiled.topo_order if node_states[nid] == "cancelled"),
        },
        "wall_seconds": wall_seconds,
        "worker_wall_seconds": worker_wall_seconds,
        "worker_compute_seconds": worker_compute_seconds,
        "parallel_speedup": parallel_speedup,
        "turns_used": total_turns,
        "tool_calls": total_tool_calls,
        "tokens": total_tokens,
        "worker_tokens": worker_tokens,
        "supervisor_tokens": supervisor_tokens,
        "nodes": node_summaries,
        "supervisor": supervisor_report,
        "changed_files": changed_files,
        "transaction_ids": transaction_ids,
        "workspace_readback": (
            "not_applicable"
            if not changed_files
            else ("matched" if all_readback_ok else "mismatch")
        ),
        "policy_violations": policy_violations,
        "verification_status": (
            "verified"
            if (overall_status == "completed" and not policy_violations and all_readback_ok)
            else "needs_review"
        ),
    }

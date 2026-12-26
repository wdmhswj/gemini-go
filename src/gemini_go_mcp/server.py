"""MCP stdio server entrypoint for gemini-go."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path

# Avoid Windows ProactorEventLoop deadlocks with stdio subprocess transports.
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from . import __version__
from .agent_loop import AgentLoopError
from .config import Config, state_dir
from .contract import TaskContractInput, compile_policy
from .dag import DagSpecInput, compile_dag
from .job_manager import DelegationJobManager, JobError
from .journal import MutationJournal
from .models import resolve_model
from .provider import ProviderError, fetch_remote_models, make_session_id
from .result_format import format_dag_result, format_sync_result
from .task_context import ContextError, TaskContext, render_context

HOST_INSTRUCTIONS = (
    "Delegate bounded coding edits, read-only analysis, and multi-module parallel DAG workflows "
    "with a Subagent Supervisor/Reviewer to OpenCode Go models (DeepSeek, GLM, Kimi, MiniMax) "
    "via Task Contracts. No chat history is inherited. For multi-module work (>= 3 modules/files "
    "with independent components), plan a DAG with disjoint write_paths and optional supervisor "
    "(review + allowlisted verify_command + bounded auto_fix_rounds) using start_dag_with_contract, "
    "then wait efficiently with wait_for_dag(dag_id, wait_seconds=150) (avoid rapid status polling). "
    "Never send secrets or grant subagent shell access. On interruption call get_mutation_recovery "
    "and inspect actual files. Review diffs and test locally."
)

mcp = FastMCP("gemini-go-mcp", instructions=HOST_INSTRUCTIONS)
job_manager = DelegationJobManager()

_READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
_AGENT_EXEC = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)
_READONLY_EXEC = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True)
_CONTROL = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)
_CANCEL = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)
_BOOKKEEPING = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
_RECOVERY_ACK = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _mode() -> str:
    mode = os.getenv("GEMINI_GO_MODE", "auto")
    if mode not in ("auto", "off"):
        raise JobError("GEMINI_GO_MODE must be 'auto' or 'off'")
    return mode


def _journal() -> MutationJournal:
    return MutationJournal(state_dir())


def _workspace_override(workspace: str) -> Path | None:
    cleaned = (workspace or "").strip()
    return Path(cleaned) if cleaned else None


def _prepare(
    task: str,
    contract: TaskContractInput,
    context: str | TaskContext,
    model: str,
    *,
    readonly: bool,
    conversation_id: str,
    workspace: str = "",
):
    if _mode() == "off":
        raise JobError("gemini-go delegation is disabled (GEMINI_GO_MODE=off)")
    if not isinstance(task, str) or not task.strip():
        raise JobError("task must be a non-empty string")
    try:
        config = Config.load(require_api_key=True, workspace_override=_workspace_override(workspace))
        if not readonly:
            config.ensure_mutation_boundary()
        policy = compile_policy(
            contract,
            readonly=readonly,
            workspace=config.workspace,
            allowed_server_tools=config.allowed_tools,
            runtime_roots=config.runtime_roots,
        )
        resolved = resolve_model(
            model,
            default_model=config.default_model,
            profiles=config.models,
            allow_direct_model_ids=config.allow_direct_model_ids,
            allowed_prefixes=config.allowed_model_prefixes,
        )
        if isinstance(context, TaskContext):
            rendered_ctx = render_context(context, policy, config.workspace)
        elif isinstance(context, str):
            rendered_ctx = context
        else:
            raise ContextError("context must be a string or TaskContext object")
    except (ContextError, ValueError, RuntimeError) as exc:
        raise JobError(str(exc)) from None

    full_task = f"{task}\n\n# Additional context\n{rendered_ctx}" if rendered_ctx else task
    session_id = make_session_id(conversation_id)
    return config, policy, resolved, full_task, session_id


def _prepare_dag(
    dag: DagSpecInput,
    *,
    conversation_id: str,
    workspace: str = "",
):
    if _mode() == "off":
        raise JobError("gemini-go delegation is disabled (GEMINI_GO_MODE=off)")
    try:
        config = Config.load(require_api_key=True, workspace_override=_workspace_override(workspace))
        compiled = compile_dag(dag, config)
    except (ContextError, ValueError, RuntimeError) as exc:
        raise JobError(str(exc)) from None
    session_id = make_session_id(conversation_id)
    return config, compiled, session_id


async def _run_sync(
    task: str,
    contract: TaskContractInput,
    context: str | TaskContext,
    model: str,
    *,
    readonly: bool,
    conversation_id: str,
    workspace: str = "",
) -> str:
    try:
        config, policy, resolved, full_task, session_id = _prepare(
            task,
            contract,
            context,
            model,
            readonly=readonly,
            conversation_id=conversation_id,
            workspace=workspace,
        )
    except JobError as exc:
        return f"ERROR: {exc}"

    cancel_event = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            job_manager.run_sync,
            full_task,
            config,
            policy,
            resolved,
            session_id=session_id,
            journal=_journal(),
            cancel_event=cancel_event,
        )
    )
    try:
        result = await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        try:
            await asyncio.shield(worker)
        except Exception:
            pass
        raise
    except (JobError, AgentLoopError, ProviderError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:
        return f"ERROR: unexpected gemini-go failure ({type(exc).__name__}): {exc}"

    return format_sync_result(result)


@mcp.tool(annotations=_READ_ONLY)
def ping(workspace: str = "") -> str:
    """Health check for gemini-go MCP server."""
    try:
        mode = _mode()
        cfg = Config.load(require_api_key=False, workspace_override=_workspace_override(workspace))
        status = (
            f"workspace={cfg.workspace} | base_url={cfg.base_url} | "
            f"default_model={cfg.default_model} ({cfg.models.get(cfg.default_model, cfg.default_model)}) | "
            f"profiles={len(cfg.models)} | tools={','.join(cfg.allowed_tools)}"
        )
    except Exception as exc:
        return f"pong from gemini-go-mcp v{__version__} | NOT_CONFIGURED ({exc})"
    return f"pong from gemini-go-mcp v{__version__} | mode={mode} | {status}"


@mcp.tool(annotations=_READ_ONLY)
def list_opencode_go_models(refresh_remote: bool = False) -> str:
    """List configured OpenCode Go model profiles and optionally query remote /models."""
    try:
        cfg = Config.load(require_api_key=refresh_remote)
    except Exception as exc:
        return _json({"ok": False, "error": str(exc)})
    payload: dict = {
        "ok": True,
        "base_url": cfg.base_url,
        "default_model": cfg.default_model,
        "allow_direct_model_ids": cfg.allow_direct_model_ids,
        "allowed_model_prefixes": list(cfg.allowed_model_prefixes),
        "profiles": dict(sorted(cfg.models.items())),
    }
    if refresh_remote:
        try:
            payload["remote_models"] = fetch_remote_models(cfg)
        except ProviderError as exc:
            payload["remote_error"] = str(exc)
    return _json(payload)


@mcp.tool(annotations=_AGENT_EXEC)
async def delegate_with_contract(
    task: str,
    contract: TaskContractInput,
    context: str | TaskContext = "",
    model: str = "deepseek-flash",
    conversation_id: str = "",
    workspace: str = "",
) -> str:
    """Run a contract-bound coding delegation on OpenCode Go (DeepSeek, GLM, Kimi, MiniMax)."""
    return await _run_sync(
        task,
        contract,
        context,
        model,
        readonly=False,
        conversation_id=conversation_id,
        workspace=workspace,
    )


@mcp.tool(annotations=_READONLY_EXEC)
async def delegate_readonly_with_contract(
    task: str,
    contract: TaskContractInput,
    context: str | TaskContext = "",
    model: str = "deepseek-flash",
    conversation_id: str = "",
    workspace: str = "",
) -> str:
    """Run a contract-bound read-only analysis delegation on OpenCode Go."""
    return await _run_sync(
        task,
        contract,
        context,
        model,
        readonly=True,
        conversation_id=conversation_id,
        workspace=workspace,
    )


@mcp.tool(annotations=_AGENT_EXEC)
def start_delegation_with_contract(
    task: str,
    contract: TaskContractInput,
    context: str | TaskContext = "",
    model: str = "deepseek-flash",
    conversation_id: str = "",
    readonly: bool = False,
    workspace: str = "",
) -> str:
    """Start a background contract-bound delegation job and return its job_id."""
    try:
        config, policy, resolved, full_task, session_id = _prepare(
            task,
            contract,
            context,
            model,
            readonly=readonly,
            conversation_id=conversation_id,
            workspace=workspace,
        )
        payload = job_manager.start(
            full_task,
            config,
            policy,
            resolved,
            session_id=session_id,
            journal=_journal(),
        )
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, **payload})


@mcp.tool(annotations=_READ_ONLY)
def get_delegation_status(job_id: str) -> str:
    """Get status of a background delegation job."""
    try:
        return _json({"ok": True, **job_manager.status(job_id)})
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})


@mcp.tool(annotations=_CONTROL)
def send_delegation_message(job_id: str, message: str) -> str:
    """Queue a steering message for a running background delegation job."""
    try:
        return _json({"ok": True, **job_manager.send_message(job_id, message)})
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})


@mcp.tool(annotations=_CANCEL)
def cancel_delegation(job_id: str) -> str:
    """Request cancellation of a running background delegation job or DAG run (job_id or dag_id)."""
    try:
        return _json({"ok": True, **job_manager.cancel(job_id)})
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})


@mcp.tool(annotations=_BOOKKEEPING)
def get_delegation_result(job_id: str) -> str:
    """Retrieve the final result of a background delegation job."""
    try:
        payload = job_manager.result(job_id)
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})
    if payload.get("status") == "completed" and isinstance(payload.get("result"), dict):
        payload["formatted"] = format_sync_result(payload["result"])
    return _json({"ok": True, **payload})


@mcp.tool(annotations=_AGENT_EXEC)
async def execute_dag_with_contract(
    dag: DagSpecInput,
    conversation_id: str = "",
    workspace: str = "",
) -> str:
    """Execute a multi-node parallel DAG + optional Subagent Supervisor/Reviewer synchronously."""
    try:
        config, compiled, session_id = _prepare_dag(
            dag,
            conversation_id=conversation_id,
            workspace=workspace,
        )
    except JobError as exc:
        return f"ERROR: {exc}"

    cancel_event = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            job_manager.run_dag_sync,
            compiled,
            config,
            session_id=session_id,
            journal=_journal(),
            cancel_event=cancel_event,
        )
    )
    try:
        result = await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        try:
            await asyncio.shield(worker)
        except Exception:
            pass
        raise
    except (JobError, AgentLoopError, ProviderError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:
        return f"ERROR: unexpected gemini-go DAG failure ({type(exc).__name__}): {exc}"

    return format_dag_result(result)


@mcp.tool(annotations=_AGENT_EXEC)
def start_dag_with_contract(
    dag: DagSpecInput,
    conversation_id: str = "",
    workspace: str = "",
) -> str:
    """Validate and start a parallel DAG + optional Subagent Supervisor in the background."""
    try:
        config, compiled, session_id = _prepare_dag(
            dag,
            conversation_id=conversation_id,
            workspace=workspace,
        )
        payload = job_manager.start_dag(
            compiled,
            config,
            session_id=session_id,
            journal=_journal(),
        )
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, **payload})


def _compact_dag_payload(payload: dict, *, include_details: bool = False) -> dict:
    out = dict(payload)
    res = out.get("result")
    if out.get("ready") and isinstance(res, dict):
        out["formatted"] = format_dag_result(res)
        if not include_details:
            sup = res.get("supervisor")
            compact_sup = None
            if isinstance(sup, dict):
                compact_sup = {
                    k: v
                    for k, v in sup.items()
                    if k not in ("rounds", "final_review")
                }
                if isinstance(compact_sup.get("last_verify"), dict):
                    lv = dict(compact_sup["last_verify"])
                    if lv.get("passed") and isinstance(lv.get("output"), str) and len(lv["output"]) > 400:
                        lv["output"] = lv["output"][-400:]
                    compact_sup["last_verify"] = lv
            out["result"] = {
                "status": res.get("status"),
                "node_count": res.get("node_count"),
                "counts": res.get("counts"),
                "wall_seconds": res.get("wall_seconds"),
                "worker_wall_seconds": res.get("worker_wall_seconds"),
                "worker_compute_seconds": res.get("worker_compute_seconds"),
                "parallel_speedup": res.get("parallel_speedup"),
                "turns_used": res.get("turns_used"),
                "tool_calls": res.get("tool_calls"),
                "tokens": res.get("tokens"),
                "worker_tokens": res.get("worker_tokens"),
                "supervisor_tokens": res.get("supervisor_tokens"),
                "changed_files": [
                    {
                        "path": f.get("path"),
                        "status": f.get("status"),
                        "readback": f.get("readback"),
                        **({"warning": f["warning"]} if f.get("warning") else {}),
                    }
                    for f in (res.get("changed_files") or [])
                ],
                "transaction_ids": res.get("transaction_ids") or [],
                "workspace_readback": res.get("workspace_readback"),
                "policy_violations": res.get("policy_violations") or [],
                "verification_status": res.get("verification_status"),
                "supervisor": compact_sup,
            }
    return out


@mcp.tool(annotations=_READ_ONLY)
def get_dag_status(dag_id: str, verbose: bool = False) -> str:
    """Get compact (or verbose) live progress of a background DAG run."""
    try:
        return _json({"ok": True, **job_manager.dag_status(dag_id, verbose=verbose)})
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})


@mcp.tool(annotations=_READ_ONLY)
async def wait_for_dag(
    dag_id: str,
    wait_seconds: int = 150,
    include_details: bool = False,
) -> str:
    """Long-poll a background DAG up to wait_seconds (1..155s); returns compact status if still running or final result when ready."""
    cancel_event = threading.Event()
    worker = asyncio.create_task(
        asyncio.to_thread(
            job_manager.wait_dag,
            dag_id,
            wait_seconds=wait_seconds,
            cancel_event=cancel_event,
        )
    )
    try:
        payload = await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel_event.set()
        try:
            await asyncio.shield(worker)
        except Exception:
            pass
        raise
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, **_compact_dag_payload(payload, include_details=include_details)})


@mcp.tool(annotations=_BOOKKEEPING)
def get_dag_result(dag_id: str, include_details: bool = False) -> str:
    """Retrieve the consolidated result and formatted handoff of a background DAG run."""
    try:
        payload = job_manager.dag_result(dag_id)
    except JobError as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, **_compact_dag_payload(payload, include_details=include_details)})


@mcp.tool(annotations=_BOOKKEEPING)
def get_mutation_recovery(workspace: str = "") -> str:
    """List pending mutation journal entries with live SHA-256 readback state."""
    try:
        cfg = Config.load(require_api_key=False, workspace_override=_workspace_override(workspace))
        pending = _journal().query(cfg.workspace)
    except Exception as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, "pending": pending, "count": len(pending)})


@mcp.tool(annotations=_RECOVERY_ACK)
def acknowledge_mutations(transaction_ids: list[str], workspace: str = "") -> str:
    """Acknowledge reviewed mutation transaction IDs after inspecting files/diffs."""
    try:
        cfg = Config.load(require_api_key=False, workspace_override=_workspace_override(workspace))
        removed, pending = _journal().acknowledge(cfg.workspace, transaction_ids)
    except Exception as exc:
        return _json({"ok": False, "error": str(exc)})
    return _json({"ok": True, "acknowledged": removed, "pending": pending})


def main() -> None:
    _ = _mode()
    mcp.run()


if __name__ == "__main__":
    main()

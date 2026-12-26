"""Full and compact handoff formatting for synchronous delegations."""
from __future__ import annotations

import json
import os
from typing import Any


def _token_summary(tokens: dict[str, Any]) -> str:
    total = int(tokens.get("total", 0) or 0)
    prompt = int(tokens.get("prompt", 0) or 0)
    completion = int(tokens.get("completion", 0) or 0)
    cache_hit = int(tokens.get("cache_hit", 0) or 0)
    details: list[str] = []
    if prompt > 0 or completion > 0:
        details.append(f"in={prompt}")
        details.append(f"out={completion}")
    if cache_hit > 0 and prompt > 0:
        pct = min(100, round(cache_hit * 100 / prompt))
        details.append(f"cache hit {pct}%")
    if details:
        return f"{total} tokens ({', '.join(details)})"
    return f"{total} tokens"


def build_handoff(result: dict[str, Any]) -> dict[str, Any] | None:
    contract = result.get("task_contract")
    if not isinstance(contract, dict):
        return None

    risks: list[str] = []
    violations = result.get("policy_violations") or []
    policy_compliance = "failed" if violations else "passed"
    if violations:
        risks.append(f"policy_violations={len(violations)}")

    max_calls = int(contract.get("max_tool_calls", 0) or 0)
    max_bytes = int(contract.get("max_mutation_bytes", 0) or 0)
    calls = int(result.get("tool_calls", 0) or 0)
    reserved = int(result.get("mutation_bytes_reserved", 0) or 0)
    resource_ok = (not max_calls or calls <= max_calls) and (not max_bytes or reserved <= max_bytes)
    resource_compliance = "passed" if resource_ok else "failed"
    if not resource_ok:
        risks.append("resource_budget_exceeded")

    evidence = result.get("workspace_evidence")
    changed_files: list[dict[str, Any]] = []
    if evidence is None:
        workspace_readback = "missing"
        mutation_integrity = "unknown"
        risks.append("workspace_evidence_missing")
    elif not evidence:
        workspace_readback = "not_applicable"
        mutation_integrity = "not_applicable"
    else:
        all_matched = True
        all_committed = True
        for item in evidence:
            warning = item.get("warning", "")
            if item.get("readback") != "matched":
                all_matched = False
            if item.get("status") != "committed":
                all_committed = False
            if warning:
                risks.append(f"{item.get('path')}: {warning}")
            changed_files.append(
                {
                    "path": item.get("path", ""),
                    "status": item.get("status", "unknown"),
                    "readback": item.get("readback", "unknown"),
                    **({"warning": warning} if warning else {}),
                }
            )
        workspace_readback = "matched" if all_matched else "mismatch"
        mutation_integrity = "verified_at_commit" if all_committed and all_matched else "unverified"

    clean = (
        policy_compliance == "passed"
        and resource_compliance == "passed"
        and workspace_readback in ("matched", "not_applicable")
        and mutation_integrity in ("verified_at_commit", "not_applicable")
        and not any(f.get("warning") for f in changed_files)
    )
    verification_status = "verified" if clean else "needs_review"

    return {
        "model": result.get("model") or {},
        "changed_files": changed_files,
        "verification": {
            "policy_compliance": policy_compliance,
            "resource_compliance": resource_compliance,
            "workspace_readback": workspace_readback,
            "mutation_integrity": mutation_integrity,
            "risks": risks,
        },
        "verification_status": verification_status,
        "needs_review": True,
    }


def format_sync_result(result: dict[str, Any]) -> str:
    model_info = result.get("model") or {}
    profile = model_info.get("profile", "unknown")
    provider_model = model_info.get("provider_model", "unknown")
    summary = (
        f"{result['final_message']}\n\n"
        f"---\n"
        f"[gemini-go] model={profile}({provider_model}), "
        f"{result['turns_used']} turns, "
        f"{result['tool_calls']} tool calls, "
        f"{_token_summary(result.get('tokens') or {})}, "
        f"{result['duration_seconds']}s"
    )
    if result.get("session_id"):
        summary += f"\n[gemini-go session] {result['session_id']}"

    handoff = build_handoff(result)
    if handoff is None:
        return summary

    if os.environ.get("GEMINI_GO_COMPACT") == "1":
        v = handoff["verification"]
        if (
            not any(item.get("warning") for item in handoff["changed_files"])
            and v["policy_compliance"] == "passed"
            and v["resource_compliance"] == "passed"
            and v["workspace_readback"] in ("matched", "not_applicable")
            and v["mutation_integrity"] in ("verified_at_commit", "not_applicable")
        ):
            compact = {
                "changed_files": [
                    {"path": item["path"], "status": item["status"]}
                    for item in handoff["changed_files"]
                ],
                "verification_status": handoff["verification_status"],
                "needs_review": handoff["needs_review"],
                "risks": v["risks"],
            }
            summary += "\n[gemini-go compact] " + json.dumps(
                compact, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            )
            return summary

    summary += "\n\n[gemini-go handoff]\n" + json.dumps(
        handoff, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    return summary


def format_dag_result(result: dict[str, Any]) -> str:
    """Format a consolidated DAG + Supervisor result for the Gemini main model."""
    status = str(result.get("status") or "unknown")
    counts = result.get("counts") or {}
    lines: list[str] = [
        f"## DAG Execution Summary ({status})",
        f"- Nodes: {counts.get('completed', 0)}/{result.get('node_count', 0)} completed"
        + (f", {counts.get('failed', 0)} failed" if counts.get("failed") else "")
        + (f", {counts.get('skipped', 0)} skipped" if counts.get("skipped") else "")
        + (f", {counts.get('cancelled', 0)} cancelled" if counts.get("cancelled") else "")
        + f" (max_concurrency={result.get('max_concurrency', 1)})",
        f"- Timing: wall={result.get('wall_seconds', 0)}s "
        f"(workers wall={result.get('worker_wall_seconds', 0)}s, "
        f"sum={result.get('worker_compute_seconds', 0)}s, "
        f"speedup={result.get('parallel_speedup', 1.0)}x)",
        f"- Usage: {result.get('turns_used', 0)} turns, {result.get('tool_calls', 0)} tool calls, "
        f"{_token_summary(result.get('tokens') or {})}",
    ]

    node_lines: list[str] = []
    for node in result.get("nodes") or []:
        model_info = node.get("model") or {}
        prof = model_info.get("profile") or model_info.get("provider_model") or "unknown"
        nid = node.get("id", "?")
        nst = node.get("status", "unknown")
        dur = node.get("duration_seconds", 0.0)
        if nst == "completed":
            files = ", ".join(node.get("changed_files") or []) or "(readonly)"
            tok_str = _token_summary(node.get("tokens") or {})
            node_lines.append(f"- `{nid}` [completed] {prof}, {dur}s, {tok_str} | files: {files}")
        else:
            err = node.get("error") or ""
            node_lines.append(f"- `{nid}` [{nst}] {prof}, {dur}s | {err}")
    if node_lines:
        lines.append("\n### Node Outcomes\n" + "\n".join(node_lines))

    sup = result.get("supervisor")
    if isinstance(sup, dict) and sup.get("enabled"):
        sup_model = (sup.get("review_model") or {}).get("provider_model", "unknown")
        sup_lines = [
            f"- Status: `{sup.get('status')}` (verdict=`{sup.get('verdict')}`, "
            f"model={sup_model}, auto_fix_rounds_used={sup.get('auto_fix_rounds_used', 0)}, "
            f"{sup.get('duration_seconds', 0)}s)"
        ]
        last_verify = sup.get("last_verify")
        if isinstance(last_verify, dict):
            v_cmd = " ".join(last_verify.get("command") or [])
            sup_lines.append(
                f"- Verify command: `{v_cmd}` -> exit={last_verify.get('returncode')} "
                f"(passed={last_verify.get('passed')}, {last_verify.get('duration_seconds', 0)}s)"
            )
            if not last_verify.get("passed") and last_verify.get("output"):
                sup_lines.append("```\n" + str(last_verify["output"])[:3000] + "\n```")
        if sup.get("error"):
            sup_lines.append(f"- Supervisor error: {sup['error']}")
        if sup.get("final_review"):
            sup_lines.append("\n" + str(sup["final_review"]).strip())
        lines.append("\n### Supervisor Review\n" + "\n".join(sup_lines))

    body = "\n".join(lines)
    if result.get("session_id"):
        body += f"\n\n[gemini-go session] {result['session_id']}"

    changed_files = result.get("changed_files") or []
    violations = result.get("policy_violations") or []
    clean = (
        result.get("verification_status") == "verified"
        and not violations
        and result.get("workspace_readback") in ("matched", "not_applicable")
    )
    if os.environ.get("GEMINI_GO_COMPACT") == "1" and clean:
        compact = {
            "changed_files": [
                {"path": item["path"], "status": item["status"]} for item in changed_files
            ],
            "status": status,
            "transaction_ids": result.get("transaction_ids") or [],
            "verification_status": result.get("verification_status", "needs_review"),
        }
        return body + "\n[gemini-go dag compact] " + json.dumps(
            compact, ensure_ascii=True, separators=(",", ":"), sort_keys=True
        )

    handoff = {
        "changed_files": changed_files,
        "policy_violations": violations,
        "status": status,
        "transaction_ids": result.get("transaction_ids") or [],
        "verification_status": result.get("verification_status", "needs_review"),
        "workspace_readback": result.get("workspace_readback", "unknown"),
    }
    return body + "\n\n[gemini-go dag handoff]\n" + json.dumps(
        handoff, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )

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

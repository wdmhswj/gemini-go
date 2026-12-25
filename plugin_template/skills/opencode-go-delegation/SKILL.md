---
name: opencode-go-delegation
description: Runbook for delegating bounded coding edits, test writing, documentation, and read-only reviews from Antigravity Gemini models to OpenCode Go subagents (DeepSeek, GLM, Kimi, MiniMax) using strict Task Contracts.
---

# OpenCode Go Subagent Delegation

Use this workflow when delegating implementation or read-only analysis from Gemini to the `gemini-go` MCP server.

## 1. Model profile selection

Call `list_opencode_go_models` if unsure which models are enabled.

| Profile | Default OpenCode Go Model ID | Best For |
| --- | --- | --- |
| `deepseek-flash` (alias `flash`) | `deepseek-v4.1-flash` | Default fast coding edits, tests, docs, reviews |
| `deepseek-pro` (alias `pro`) | `deepseek-v4-pro` | Harder refactors and deeper reasoning |
| `deepseek-fast` | `deepseek-v4.1-flash-fast` | Low-latency small edits or scans |
| `glm` | `glm-5.3` | Multi-step implementation and code review |
| `glm-flash` | `glm-5.3-flash` | Fast GLM tasks |
| `glm-5.4` | `glm-5.4` | Complex reasoning/coding via GLM |
| `kimi` | `kimi-k3.2-flash` | Long-context reading and analysis |
| `minimax` | `minimax-m4` | Alternative coding/generation passes |
| `minimax-flash` | `minimax-m3.1-flash` | Fast MiniMax iterations |

Allowlisted direct model IDs (prefixes: `deepseek`, `glm`, `kimi`, `minimax`, `qwen`) are accepted when `allow_direct_model_ids` is enabled in `~/.gemini-go/config.json`.

## 2. Crafting minimal Task Contracts

- Use `delegate_readonly_with_contract` for audits, scans, and reviews (`write_paths` must be `[]`, only `Read`/`Glob`/`Grep` allowed).
- Use `delegate_with_contract` for edits (`Read`, `Write`, `Edit`, `Glob`, `Grep`, `NotebookEdit`). Note: `Write` only creates new files; use `Edit` to modify existing files.
- Scope `read_paths` and `write_paths` to the smallest workspace-relative file list possible.
- If the plugin is installed globally and the current project differs from the default workspace reported by `ping`, pass `"workspace": "<abs-path>"` explicitly on delegation and recovery calls.
- Set `constraints.success_checks` once; never duplicate acceptance checks in `task`.
- Never include secrets or request Bash execution.

Example read-only contract with structured context:

```json
{
  "model": "deepseek-flash",
  "task": "Review error handling and list any missing edge-case branches.",
  "context": {
    "keys": ["contract", "format"],
    "delta": "Focus on readback failures after file writes."
  },
  "contract": {
    "version": 1,
    "intent": "review",
    "permissions": {
      "tools": ["Read"],
      "read_paths": ["gemini-go.context.json", "src/gemini_go_mcp/result_format.py"],
      "write_paths": []
    },
    "constraints": {
      "success_checks": ["Explain every condition that falls back to full handoff output"]
    }
  }
}
```

## 3. Structured `*.context.json` rules

- Only store non-sensitive, verified facts (UTF-8 JSON object, string values, max 64 KiB).
- Authorize **at most one** `*.context.json` path explicitly (no globs) in `read_paths`, with `Read` enabled, and never in `write_paths` or `deny_paths`.
- At most 12 unique `keys` are preloaded per call; expanded JSON context must be <= 4096 characters.

## 4. Background delegation and steering

For longer jobs:
1. Call `start_delegation_with_contract` to receive a `job_id`.
2. Poll `get_delegation_status` (or send steering hints via `send_delegation_message`).
3. Retrieve the final payload with `get_delegation_result`, or stop with `cancel_delegation`.

## 5. Compact mode

Set `GEMINI_GO_COMPACT=1` in the MCP server `env` block to emit `[gemini-go compact] {...}` when all verification checks pass (`policy_compliance`, `resource_compliance`, `workspace_readback`, `mutation_integrity`). Any warning or anomaly automatically falls back to the full `[gemini-go handoff]` output.

## 6. Mutation recovery workflow

If a delegation ends with `output_truncated`, timeout, cancellation, or warnings:
1. Call `get_mutation_recovery` to inspect pending transactions and live SHA-256 readback state.
2. Inspect the actual files on disk and review the diff.
3. Call `acknowledge_mutations` with the reviewed `transaction_ids`.
4. Issue a smaller follow-up delegation for only the unfinished section.

# Gemini planning and OpenCode Go subagent execution

In this workspace, Antigravity's Gemini family models (Gemini 4 Neon, Carbon, Hydrogen, Helium, or Orchestrator) own planning, task contract definition, diff/test verification, and final review. Use `gemini-go` MCP tools (`delegate_with_contract`, `delegate_readonly_with_contract`, `start_delegation_with_contract`) when delegation is cost-effective.

## When to delegate vs execute directly (cost/ROI threshold)

- **Execute directly in Gemini** (do NOT delegate): small or medium tasks affecting ≤ 5 files or roughly ≤ 1,000 lines total — especially when running on fast/low-cost **Gemini Helium**, or for quick follow-up fixes (e.g., 1-line test/syntax tweaks). Direct execution is faster and consumes fewer total Gemini tokens on small scopes.
- **Delegate to `gemini-go`**:
  - Large, multi-file tasks (≥ 8–10 files, bulk refactors, migrations, batch test/doc generation).
  - Whenever the user explicitly asks to use `gemini-go`, OpenCode Go, DeepSeek, GLM, Kimi, or MiniMax.
  - Long-running generation where offloading output tokens from Neon/Carbon saves main-model quota.
- Keep ordinary Q&A and architectural planning local.

## Model selection

- Default profile: `deepseek-flash` (maps to OpenCode Go `deepseek-v4.1-flash`).
- Prefer `deepseek-fast` (`deepseek-v4.1-flash-fast`) for latency-sensitive edits, small refactors, or reviews.
- Other supported profiles: `deepseek-pro` (`deepseek-v4-pro`), `glm` (`glm-5.3`), `glm-flash` (`glm-5.3-flash`), `glm-5.4` (`glm-5.4`), `kimi` (`kimi-k3.2-flash`), `minimax` (`minimax-m4`), `minimax-flash` (`minimax-m3.1-flash`), or an allowlisted direct OpenCode Go model ID.
- Use `list_opencode_go_models` to inspect configured profiles or refresh the remote model catalog.

## Permissions and safety

- Set `contract.permissions.read_paths` and `write_paths` explicitly to the minimum relevant workspace-relative files.
- When installed globally and working in a project different from the default workspace reported by `ping`, pass `workspace` explicitly to `delegate_with_contract`, `delegate_readonly_with_contract`, `start_delegation_with_contract`, `get_mutation_recovery`, and `acknowledge_mutations`.
- Never share credentials, API keys, `.env` files, private personal data, or unrelated files.
- Never grant shell access in contracts (Bash is disabled in contract-bound runs).
- If the MCP tool or `OPENCODE_GO_API_KEY` is unavailable, report the blocker clearly and do not silently substitute another external provider. Explicit user instructions override these defaults.

## Lean review, context, and long tasks

- For nontrivial synchronous work, pass a structured `context` object with only needed fields (`goal`, `decisions`, `interfaces`, `delta`). Reuse stable project facts via `keys` from one explicit read-only `*.context.json` file in `read_paths`. Put acceptance checks once in `contract.constraints.success_checks`.
- **Lean review**: after a `verified` delegation (`workspace_readback: "matched"`), run local tests/checks first and inspect diffs or targeted sections rather than re-reading entire 500+ line generated files into the main Gemini context.
- For tasks expected to run longer than ~2 minutes, prefer `start_delegation_with_contract` + polling (`get_delegation_status` / `get_delegation_result`) to avoid host MCP call timeouts.
- On `output_truncated`, `APIConnectionError`, timeout, or cancellation, call `get_mutation_recovery` **first** to inspect committed files before retrying. Preserve completed edits and only delegate missing sections. Never apply partial output or expand permissions.

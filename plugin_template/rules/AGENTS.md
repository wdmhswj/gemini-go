# Gemini planning and OpenCode Go subagent execution

In this workspace, Antigravity's Gemini family models (Gemini 4 Neon, Carbon, Hydrogen, or Orchestrator) own planning, task contract definition, diff inspection, local test execution, and final review. For each implementation request, define the deliverables, exact target files, and acceptance checks, then delegate concrete edits, code/test writing, documentation, and bounded read-only analysis to the `gemini-go` MCP tools (`delegate_with_contract` and `delegate_readonly_with_contract`). Keep ordinary Q&A and architectural planning local.

## Model selection

- Default profile: `deepseek-flash` (maps to OpenCode Go `deepseek-v4.1-flash`).
- Other supported OpenCode Go profiles: `deepseek-pro` (`deepseek-v4-pro`), `deepseek-fast` (`deepseek-v4.1-flash-fast`), `glm` (`glm-5.3`), `glm-flash` (`glm-5.3-flash`), `glm-5.4` (`glm-5.4`), `kimi` (`kimi-k3.2-flash`), `minimax` (`minimax-m4`), `minimax-flash` (`minimax-m3.1-flash`), or an allowlisted direct OpenCode Go model ID.
- Choose the profile matching the task or the user's explicit request; use `list_opencode_go_models` to inspect configured profiles or refresh the remote model catalog.

## Permissions and safety

- Set `contract.permissions.read_paths` and `write_paths` explicitly to the minimum relevant workspace-relative files.
- When installed globally and working in a project different from the default workspace reported by `ping`, pass `workspace` explicitly to `delegate_with_contract`, `delegate_readonly_with_contract`, `start_delegation_with_contract`, `get_mutation_recovery`, and `acknowledge_mutations`.
- Never share credentials, API keys, `.env` files, private personal data, or unrelated files.
- Never grant shell access in contracts (Bash is disabled in contract-bound runs).
- Always inspect the actual diff and run relevant tests/checks locally in Antigravity before concluding. Report delegation and verification outcomes accurately.
- If the MCP tool or `OPENCODE_GO_API_KEY` is unavailable, report the blocker clearly and do not silently substitute another external provider. Explicit user instructions override these defaults.

## Structured context and long tasks

- For nontrivial synchronous work, pass a structured `context` object with only needed fields (`goal`, `decisions`, `interfaces`, `delta`).
- To reuse stable project facts, pass `keys` referencing a single explicitly authorized read-only `*.context.json` file in `read_paths` (with `Read` enabled). Never repeat facts in `task`. Put acceptance checks once in `contract.constraints.success_checks`.
- Prefer focused `Edit` calls on existing files and split large new files into independently verifiable sections.
- On `output_truncated`, cancellation, or interruption, inspect `get_mutation_recovery` and the actual workspace files before continuing. Preserve completed edits and start a smaller follow-up delegation for only the missing section. Never apply partial output or expand permissions.

# Gemini planning and OpenCode Go subagent execution

In this workspace, Antigravity's Gemini family models (Gemini 4 Neon, Carbon, Hydrogen, Helium, or Orchestrator) own architecture planning, DAG & Task Contract design, final evaluation, and local verification. Use `gemini-go` MCP tools when delegation is cost-effective.

## When to delegate vs execute directly (cost/ROI threshold)

- **Execute directly in Gemini** (do NOT delegate): small or medium tasks affecting ≤ 5 files or roughly ≤ 1,000 lines total — especially on fast/low-cost **Gemini Helium**, or for quick follow-up fixes (e.g., 1-line test/syntax tweaks). Direct execution is faster and consumes fewer total Gemini tokens on small scopes.
- **Delegate via DAG Parallel + Subagent Supervisor (`start_dag_with_contract` / `execute_dag_with_contract`)**:
  - Multi-module projects, feature builds, refactors, or test/doc suites affecting ≥ 6–8 files where independent modules can be authored in parallel.
  - Design the module interfaces once in `dag.shared_context`, split files into DAG `nodes` with `depends_on` edges and **disjoint `write_paths`** for parallel nodes, and attach a `supervisor` (`model`, optional allowlisted `verify_command` such as `["pytest", "-q"]`, `auto_fix_rounds: 1`, `fast_confirm_on_verify_pass: true`) so OpenCode Go subagents execute concurrently, verify, review, and auto-fix before handing back to Gemini for final evaluation!
  - Prefer **`start_dag_with_contract`** + **`wait_for_dag(dag_id, wait_seconds=150)`** (instead of rapid `schedule` + `get_dag_status` polling loops!) so each wait takes 1 single MCP call (~2.5 min) with minimal tokens and returns the final consolidated result automatically when ready!
  - **Keep DAG specs lean**: when a detailed `SPEC.md` or design doc already exists in the workspace, include it in `read_paths` and keep `dag.shared_context` and node `task` concise (cite spec sections + cross-module interface deltas instead of re-typing the entire spec into JSON).
- **Delegate a single contract (`delegate_with_contract` / `delegate_readonly_with_contract` / `start_delegation_with_contract`)**:
  - Standalone bulk generation, read-only audits, or whenever the user explicitly asks to use `gemini-go`, OpenCode Go, DeepSeek, GLM, Kimi, or MiniMax.
- Keep ordinary Q&A and architectural planning local.

## Model selection

- Default profile: `deepseek-flash` (maps to OpenCode Go `deepseek-v4.1-flash`).
- Prefer `deepseek-fast` (`deepseek-v4.1-flash-fast`) for latency-sensitive edits, small refactors, or quick reviews.
- Other supported profiles: `deepseek-pro` (`deepseek-v4-pro`), `glm` (`glm-5.3`), `glm-flash` (`glm-5.3-flash`), `glm-5.4` (`glm-5.4`), `kimi` (`kimi-k3.2-flash`), `minimax` (`minimax-m4`), `minimax-flash` (`minimax-m3.1-flash`), or an allowlisted direct OpenCode Go model ID.
- Use `list_opencode_go_models` to inspect configured profiles or refresh the remote model catalog.

## Permissions and safety

- Set `contract.permissions.read_paths` and `write_paths` explicitly to the minimum relevant workspace-relative files.
- Parallel DAG nodes (nodes without a `depends_on` ordering between them) MUST have disjoint `write_paths`; sequential nodes linked by `depends_on` may share `write_paths`.
- When installed globally and working in a project different from the default workspace reported by `ping`, pass `workspace` explicitly to delegation, DAG, and recovery calls.
- Never share credentials, API keys, `.env` files, private personal data, or unrelated files.
- Never grant shell access in contracts (Bash is disabled for subagents; `supervisor.verify_command` only accepts strictly allowlisted local test commands run by the MCP server with API keys stripped).
- If the MCP tool or `OPENCODE_GO_API_KEY` is unavailable, report the blocker clearly and do not silently substitute another external provider. Explicit user instructions override these defaults.

## Lean review, context, and recovery

- Put shared module contracts/interfaces once in `dag.shared_context` (or reuse verified facts via `keys` from one explicit read-only `*.context.json`). Put acceptance checks once in `contract.constraints.success_checks`.
- **Lean review**: after a `verified` delegation or DAG (`workspace_readback: "matched"`, Supervisor `VERDICT: PASS`), inspect the consolidated handoff and run final local checks rather than re-reading every generated file into Gemini's context. If issues remain (`NEEDS_FIX`), Gemini fixes and tests them directly.
- On `output_truncated`, `APIConnectionError`, timeout, or cancellation, call `get_mutation_recovery` **first** to inspect committed files before retrying. Acknowledge reviewed `transaction_ids` via `acknowledge_mutations`.

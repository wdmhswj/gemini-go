---
name: opencode-go-delegation
description: Runbook for delegating bounded coding edits, parallel DAG workflows with a Subagent Supervisor/Reviewer, test writing, documentation, and read-only reviews from Antigravity Gemini models to OpenCode Go subagents (DeepSeek, GLM, Kimi, MiniMax) using strict Task Contracts.
---

# OpenCode Go Subagent Delegation

Use this workflow when delegating implementation, multi-module DAG builds, or read-only analysis from Gemini to the `gemini-go` MCP server.

## 1. Model profile selection

Call `list_opencode_go_models` if unsure which models are enabled.

| Profile | Default OpenCode Go Model ID | Best For |
| --- | --- | --- |
| `deepseek-flash` (alias `flash`) | `deepseek-v4.1-flash` | Default fast coding edits, DAG workers, tests, docs, reviews |
| `deepseek-pro` (alias `pro`) | `deepseek-v4-pro` | Harder refactors, Supervisor review on complex systems |
| `deepseek-fast` | `deepseek-v4.1-flash-fast` | Low-latency small edits or fast reviews |
| `glm` | `glm-5.3` | Multi-step implementation and cross-model Supervisor review |
| `glm-flash` | `glm-5.3-flash` | Fast GLM tasks |
| `glm-5.4` | `glm-5.4` | Complex reasoning/coding via GLM |
| `kimi` | `kimi-k3.2-flash` | Long-context reading and analysis |
| `minimax` | `minimax-m4` | Alternative coding/generation passes |
| `minimax-flash` | `minimax-m3.1-flash` | Fast MiniMax iterations |

Allowlisted direct model IDs (prefixes: `deepseek`, `glm`, `kimi`, `minimax`, `qwen`) are accepted when `allow_direct_model_ids` is enabled in `~/.gemini-go/config.json`.

## 2. Parallel DAG + Subagent Supervisor workflow (recommended for multi-module work)

Instead of dispatching 6–15 files serially one turn at a time from Gemini, plan the entire dependency graph ONCE and let `gemini-go` run independent nodes in parallel + automatically inject upstream handoffs + run a DeepSeek Supervisor to verify, review, and auto-fix:

1. **Plan once in Gemini (keep JSON concise!)**:
   - Put shared types, interfaces, and conventions once in `dag.shared_context`. If a detailed `SPEC.md` or design doc already exists on disk, authorize it in `read_paths` and reference its sections instead of repeating full requirements in `shared_context` or `task` (saves 60–75% of planner output tokens!).
   - Split work into `dag.nodes` (`id`, `task`, `contract`, `depends_on`, optional `model`, `readonly`, `max_retries`). Coding nodes with `Read` enabled automatically gain read access to their own `write_paths`.
   - Parallel nodes (no transitive `depends_on` edge between them) **must have disjoint `write_paths`** (validated upfront before any API call!).
   - Downstream nodes automatically receive concise `# Upstream node handoffs` (changed files + summaries) from their direct `depends_on` predecessors.
2. **Attach a Subagent Supervisor (`dag.supervisor`)**:
   - `model`: read-only reviewer model (e.g. `"deepseek-flash"`, `"deepseek-pro"`, or `"glm"`).
   - `verify_command` (optional): strictly allowlisted local check argv (`["pytest", "-q", "tests/"]`, `["python", "-m", "pytest", "-q"]`, `["go", "test", "./..."]`, `["cargo", "test"]`, `["npm", "test"]`, etc.; `shell=False`, no `-c`/`-e`, API keys stripped from env!). Subagents never have shell access.
   - `auto_fix_rounds`: `1` (0..3). If `verify_command` fails or Supervisor returns `VERDICT: NEEDS_FIX`, the Supervisor dispatches a bounded fix subagent scoped strictly to the DAG's `write_paths`, then re-runs verification and review before returning to Gemini!
   - `fast_confirm_on_verify_pass`: `true` (default). After an auto-fix makes `verify_command` pass (`exit=0`), the follow-up Supervisor confirmation scopes `read_paths` strictly to only the files modified by the fix so it finishes in seconds instead of re-auditing the whole repo.
3. **Wait efficiently with `wait_for_dag` (DO NOT rapid-poll!)**:
   - Launch with **`start_dag_with_contract`** (background, returns `dag_id`).
   - Wait using **`wait_for_dag(dag_id, wait_seconds=150)`** — it long-polls inside the MCP server up to 150s (safely under Antigravity's 3-minute MCP timeout), returns a tiny compact status if still running, and returns the final consolidated result immediately as soon as the DAG completes! Repeat `wait_for_dag` only if `ready` is still `false`.
   - Avoid using `schedule(30s)` + `get_dag_status` loops (which waste dozens of planner turns).
   - Use **`execute_dag_with_contract`** (sync) only for small fast DAGs (<2 minutes).

Example multi-wave DAG with Supervisor:

```json
{
  "workspace": "e:\\workspace\\my-project",
  "dag": {
    "version": 1,
    "goal": "Implement pkg/models.py, pkg/storage.py, pkg/service.py and unit tests",
    "shared_context": "Package name is pkg. Python 3.12 dataclasses. Storage exposes save/load; Service wraps Storage.",
    "default_model": "deepseek-flash",
    "max_concurrency": 3,
    "nodes": [
      {
        "id": "models",
        "task": "Create pkg/__init__.py and pkg/models.py with Item dataclass and ValidationError.",
        "contract": {
          "version": 1,
          "intent": "implement",
          "permissions": {
            "read_paths": ["pkg/**"],
            "write_paths": ["pkg/__init__.py", "pkg/models.py"]
          }
        }
      },
      {
        "id": "storage",
        "depends_on": ["models"],
        "task": "Create pkg/storage.py implementing JSON-backed ItemStore.",
        "contract": {
          "version": 1,
          "intent": "implement",
          "permissions": {
            "read_paths": ["pkg/**"],
            "write_paths": ["pkg/storage.py"]
          }
        }
      },
      {
        "id": "service",
        "depends_on": ["models"],
        "task": "Create pkg/service.py implementing ItemService validation and orchestration.",
        "contract": {
          "version": 1,
          "intent": "implement",
          "permissions": {
            "read_paths": ["pkg/**"],
            "write_paths": ["pkg/service.py"]
          }
        }
      },
      {
        "id": "tests",
        "depends_on": ["storage", "service"],
        "task": "Create tests/test_pkg.py covering models, storage, and service edge cases.",
        "contract": {
          "version": 1,
          "intent": "implement",
          "permissions": {
            "read_paths": ["pkg/**", "tests/**"],
            "write_paths": ["tests/test_pkg.py"]
          }
        }
      }
    ],
    "supervisor": {
      "enabled": true,
      "model": "deepseek-flash",
      "fix_model": "deepseek-flash",
      "verify_command": ["pytest", "-q", "tests/test_pkg.py"],
      "auto_fix_rounds": 1
    }
  }
}
```

4. **Final evaluation in Gemini**:
   - Inspect the consolidated DAG handoff (`status`, `parallel_speedup`, Supervisor verdict, `verify_command` exit code, `changed_files`).
   - If `NEEDS_FIX` or partial failure remains after auto-fix, Gemini diagnoses and fixes the remaining issue locally and re-runs tests.
   - Acknowledge reviewed `transaction_ids` via `acknowledge_mutations`.

## 3. Single Task Contracts (for standalone tasks or read-only audits)

- Use `delegate_readonly_with_contract` for audits, scans, and reviews (`write_paths` must be `[]`, only `Read`/`Glob`/`Grep` allowed).
- Use `delegate_with_contract` for single-scope edits (`Write` only creates new files; use `Edit` to modify existing files).
- Concurrent single delegations touching **disjoint `write_paths`** (and concurrent read-only runs) are allowed on the same workspace; overlapping `write_paths` are rejected cleanly.
- If the plugin is installed globally and the current project differs from the default workspace reported by `ping`, pass `"workspace": "<abs-path>"` explicitly on delegation, DAG, and recovery calls.

## 4. Structured `*.context.json` rules

- Only store non-sensitive, verified facts (UTF-8 JSON object, string values, max 64 KiB).
- Authorize **at most one** `*.context.json` path explicitly (no globs) in `read_paths`, with `Read` enabled, and never in `write_paths` or `deny_paths`.
- At most 12 unique `keys` are preloaded per call; expanded JSON context must be <= 4096 characters.

## 5. Background delegation and steering

For single long jobs:
1. Call `start_delegation_with_contract` to receive a `job_id`.
2. Poll `get_delegation_status` (or send steering hints via `send_delegation_message`).
3. Retrieve the final payload with `get_delegation_result`, or stop with `cancel_delegation`.

## 6. Compact mode & Mutation recovery

- Set `GEMINI_GO_COMPACT=1` in `mcp_config.json` (or install with `--compact`) to emit `[gemini-go compact]` / `[gemini-go dag compact]` when all checks pass cleanly; any warning or `NEEDS_FIX` falls back to the full handoff.
- On `output_truncated`, timeout, cancellation, or warnings: call `get_mutation_recovery`, inspect actual files on disk, call `acknowledge_mutations`, and issue a targeted follow-up for only unfinished work.

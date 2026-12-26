# gemini-go

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

在 **Google Antigravity** 环境中实现的 `astra-go` 对应项目：由 **Gemini 家族主模型**（Gemini 4 Neon / Carbon / Hydrogen / Orchestrator）负责规划、定义任务契约（Task Contract）、审查 diff 与本地测试验收，通过本地 **MCP Stdio 子代理**把具体编码、测试、文档与只读分析任务委派给 **OpenCode Go**（`https://opencode.ai/inference/go/openai/v1`）上的 **DeepSeek、GLM、Kimi、MiniMax** 等模型。

## 与 `astra-go` 的架构对比

| 维度 | `astra-go` | `gemini-go` |
| --- | --- | --- |
| 宿主环境 | Codex / ChatGPT Desktop | Google Antigravity |
| 主规划模型 | GPT-6.3 Astra | Gemini 4 Neon / Carbon / Hydrogen / Orchestrator |
| 配置与规则形态 | `.codex/config.toml` + `AGENTS.md` | Antigravity 原生 Plugin（`plugin.json` + `mcp_config.json` + `rules/AGENTS.md` + `skills/`）或 standalone（`.agents/mcp_config.json` + `GEMINI.md`） |
| 子代理模型路由 | 固定 `flash` → `deepseek-v4.1-flash` | 多模型 profile：`deepseek-flash` / `deepseek-pro` / `deepseek-fast` / `glm` / `glm-flash` / `glm-5.4` / `kimi` / `minimax` / `minimax-flash` 及白名单直传模型 ID |
| Session 亲和头 | 基于 `CODEX_THREAD_ID` | 按 `conversation_id` → `ANTIGRAVITY_CONVERSATION_ID` → `ANTIGRAVITY_ROOT_CONVERSATION_ID` → `CODEX_THREAD_ID` 派生 `x-opencode-session` |
| 配置目录 | `~/.deepseek-mcp/config.json` | `~/.gemini-go/config.json`（不写入 `api_key`，与 `astra-go` 完全隔离） |
| 凭证隔离 | Go 专用环境变量 | 仅向 `opencode.ai` 域名发送 `OPENCODE_GO_API_KEY`，永不向 loopback 或第三方地址泄漏 |

## 支持的 OpenCode Go 模型

| Profile 别名 | 默认映射的模型 ID | 适用场景 |
| --- | --- | --- |
| `deepseek-flash`（或 `flash`） | `deepseek-v4.1-flash` | 默认快速实现、测试编写、文档与审查 |
| `deepseek-pro`（或 `pro`） | `deepseek-v4-pro` | 复杂重构与深度推理 |
| `deepseek-fast` | `deepseek-v4.1-flash-fast` | 低延迟小改动 |
| `glm` | `glm-5.3` | 多步骤实现与代码审查 |
| `glm-flash` | `glm-5.3-flash` | 快速 GLM 任务 |
| `glm-5.4` | `glm-5.4` | GLM 复杂推理与编码 |
| `kimi` | `kimi-k3.2-flash` | 长上下文阅读与分析 |
| `minimax` | `minimax-m4` | 备选编码与生成 |
| `minimax-flash` | `minimax-m3.1-flash` | 快速 MiniMax 迭代 |

当 `~/.gemini-go/config.json` 中 `allow_direct_model_ids` 为 `true`（默认）时，还允许直接传入匹配前缀（`deepseek`、`glm`、`kimi`、`minimax`、`qwen`）的 OpenCode Go 模型 ID。调用 MCP 工具 `list_opencode_go_models(refresh_remote=true)` 可拉取远端最新 `/models` 列表。

## 安装（建议装在目标工作区之外）

Windows PowerShell：

```powershell
$runtime = Join-Path $HOME "gemini-go-runtime"
$py = Join-Path $runtime "Scripts\python.exe"
uv venv --python 3.12 $runtime
uv pip install --python "$py" .
```

部署为目标工作区的 Antigravity 插件（默认 `<workspace>/.agents/plugins/gemini-go/`）：

```powershell
& $py deploy.py install --workspace PATH
& $py deploy.py check --workspace PATH
```

若要全局生效（部署到 `~/.gemini/config/plugins/gemini-go/`，不修改 `~/.gemini/config/config.json`）：

```powershell
& $py deploy.py install --workspace PATH --scope global
```

也支持 standalone 模式（写入 `<workspace>/.agents/mcp_config.json` 与 `<workspace>/GEMINI.md` 托管块）：

```powershell
& $py deploy.py install --workspace PATH --mode standalone
```

卸载并恢复未修改的备份：

```powershell
& $py deploy.py uninstall --workspace PATH
```

## 设置密钥

Windows 上禁止把 `api_key` 写入 `config.json`。推荐设置 User 级环境变量或启动 Antigravity 的当前 shell 环境变量 `OPENCODE_GO_API_KEY`（Windows 下若当前进程未继承新设置的 User 级环境变量，服务端会只读回退读取 `HKCU\Environment`，且仅向 `opencode.ai` 域名发送）：

PowerShell：

```powershell
$env:OPENCODE_GO_API_KEY=[Net.NetworkCredential]::new("",(Read-Host "OpenCode Go key" -AsSecureString)).Password
```

bash：

```bash
read -rs OPENCODE_GO_API_KEY; export OPENCODE_GO_API_KEY
```

## 验证与测试

```powershell
# 1. 离线握手 + list_tools + ping + models 列表（无需密钥）
& $py verify.py --workspace PATH

# 2. 离线端到端 Mock 验证（本地回环模拟 OpenCode Go，验证 deepseek-flash Write + glm Read + recovery）
& $py verify.py --workspace PATH --mock

# 3. 在线真实委派验证（需要 OPENCODE_GO_API_KEY）
& $py verify.py --workspace PATH --live --model deepseek-flash
& $py verify.py --workspace PATH --live --model glm
```

在项目目录内运行完整测试套件：

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```

## 暴露的 MCP 工具（16 个）

### 基础与单任务委派（11 个）
- `ping`：健康检查与配置摘要
- `list_opencode_go_models`：列出本地配置的模型 profile 与可选远端 `/models`
- 全局安装后，如果当前对话所在的项目目录与 `ping` 返回的默认 `workspace` 不同，请在调用委派、DAG 及恢复工具时显式传入 `workspace` 参数（如 `"workspace": "D:\\projects\\my-app"`）。
- `delegate_with_contract`：同步契约编码委派（禁止 Bash；`Write` 仅创建新文件，修改用 `Edit`；不同文件的写任务可并发执行）
- `delegate_readonly_with_contract`：同步契约只读委派（`write_paths` 必须为空，可自由并发）
- `start_delegation_with_contract`：后台启动单任务契约委派并返回 `job_id`
- `get_delegation_status`：查询后台单任务状态
- `send_delegation_message`：向运行中的后台任务投递纠偏/引导消息（不可扩权）
- `cancel_delegation`：取消运行中的后台单任务（`job_id`）或后台 DAG（`dag_id`）
- `get_delegation_result`：获取后台单任务结果
- `get_mutation_recovery`：列出待确认的变更日志与实时 SHA-256 回读状态
- `acknowledge_mutations`：确认已审查的 `transaction_ids`

### DAG 并行 + 子代理监工（5 个，v0.2.0 / v0.2.1）
- `execute_dag_with_contract`：同步执行多节点有向无环图（DAG）与可选子代理监工（适合预计 < 2 分钟的中小 DAG）
- `start_dag_with_contract`：后台启动 DAG + 子代理监工并返回 `dag_id`（推荐用于多波次大项目，彻底规避宿主 3 分钟单次工具超时）
- `wait_for_dag`：**服务端长轮询等待工具**（默认阻塞至多 150 秒，在宿主 3 分钟超时内安全等待；完成立即返回紧凑汇总结果，未完成返回极简状态，彻底消除高频轮询主模型 token 浪费）
- `get_dag_status`：即时查询后台 DAG 紧凑进度（传 `verbose=true` 查看逐节点明细）
- `get_dag_result`：获取汇总后的 DAG 交付报告（默认紧凑 JSON + Markdown 摘要，不再溢出到磁盘；含并行加速比、监工审查结论、校验命令退出码、总 token 统计与全部 `transaction_ids`）

### DAG 并行与子代理监工特性（v0.2.0）
- **文件级互斥锁（File-Disjoint Locking）**：基于保守 glob 相交判定，允许 `write_paths` 互不相交的并行节点或单任务真正并发写入，同时阻止潜在写冲突；DAG 静态编译期即完成环检测、策略编译与并行写冲突校验，零 API 浪费。
- **上游自动交接（Upstream Handoff Injection）**：上游节点完成后自动将修改文件清单与精简摘要注入直接下游节点，无需 Gemini 主模型逐轮中转。
- **节点级瞬态重试与断点恢复**：节点遇到网络/限流/截断等可重试错误时自动结合 `MutationJournal` 断点恢复并重试。
- **DeepSeek 子代理监工（Supervisor Reviewer + Auto-Fix）**：DAG 节点完成后，先由 MCP 服务端执行主模型指定的白名单本地校验命令（`shell=False`、剥离全部 API Key 环境变量、禁止 `-c`/`-e` 内联代码执行；子代理本身仍无 Bash 权限），再由只读监工子代理（如 `deepseek-flash` / `deepseek-pro` / `glm`）审查跨模块一致性与测试失败根因；若返回 `VERDICT: NEEDS_FIX` 且配置了 `auto_fix_rounds`，监工自动在原 DAG `write_paths` 边界内派发修复子代理并复测，最后一次汇总交付给 Gemini 主模型做终审与兜底。

## 结构化上下文与紧凑模式

- **结构化 `TaskContext`**：同步委派支持传入 `context: {"goal": "...", "decisions": "...", "interfaces": "...", "delta": "...", "keys": [...]}`。`keys` 仅从 `read_paths` 中**唯一显式授权的只读 `*.context.json`** 读取（最多 12 个键、源文件 ≤ 64 KiB、展开结果 ≤ 4096 字符）。本仓库根目录的 [gemini-go.context.json](gemini-go.context.json) 即为示例。
- **紧凑回复**：在 `mcp_config.json` 的 `env` 中添加 `"GEMINI_GO_COMPACT": "1"`（或安装时传 `--compact`）。仅当策略、资源、回读与变更完整性全部通过且无警告时输出 `[gemini-go compact]`，否则自动回退为完整 `[gemini-go handoff]`。

## 配置示例（`~/.gemini-go/config.json`）

```json
{
  "base_url": "https://opencode.ai/inference/go/openai/v1",
  "default_model": "deepseek-flash",
  "allow_direct_model_ids": true,
  "allowed_model_prefixes": ["deepseek", "glm", "kimi", "minimax", "qwen"],
  "reasoning_effort": "provider-default",
  "context_window": 1000000,
  "max_output_tokens": 65536,
  "max_turns": 50,
  "max_run_seconds": 1800
}
```

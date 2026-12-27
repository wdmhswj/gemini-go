# `gemini-go` 对比实验标准流程

用于客观评估 **纯 Gemini 主模型直接执行（对照组 A）** 与 **Gemini + `gemini-go` OpenCode Go 子代理（实验组 B）** 在交付质量、耗时、Token 消耗及 API 费用上的差异。

---

## 流程图

```mermaid
flowchart LR
    S1["1. 准备统一 SPEC 与独立验收测试"] --> S2["2. 启动两个隔离的子代理会话"]
    S2 --> A["对照组 A: 纯 Gemini 直出"]
    S2 --> B["实验组 B: Gemini + gemini-go DAG"]
    A --> S3["3. 独立验收测试集统一打分"]
    B --> S3
    S3 --> S4["4. 提取日志 Token 与耗时并换算成本"]
    S4 --> S5["5. 清理临时目录与变更日志"]
```

---

## 步骤清单

### 1. 准备统一规格与隔离目录
- 在工作区下建立互不重叠的临时实验目录，例如：
  - 对照组 A：`_ab_bench/arm_direct/`
  - 实验组 B：`_ab_bench/arm_dag/`
- 向两个目录写入**完全一致的 `SPEC.md`**（明确文件清单、接口签名、边界条件与最低测试数要求）。
- 在实验目录之外（如 scratch 目录）预先准备**各实验组不可见**的第三方验收测试脚本（`accept_*.py` + `conftest.py` 通过 `--arm-dir` 动态加载不同组的包），防止“自己写测试自己过”。

### 2. 控制变量与隔离执行
- 使用 `invoke_subagent(TypeName="self", Model="inherit")` 并行启动两个**零历史上下文**的独立子代理，避免主对话历史干扰结果或污染 Token 统计。
- **唯一自变量**：
  - **对照组 A**：显式禁止调用任何 `gemini-go` MCP 工具，仅用原生文件读写与终端工具完成实现并跑通 `pytest`。
  - **实验组 B**：使用 `gemini-go`（推荐 `start_dag_with_contract` + `wait_for_dag` + 子代理监工 `supervisor`）委派编码与测试，主模型只做规划、终审与必要兜底，并在结束后调用 `acknowledge_mutations`。
- 两组使用相同的主模型版本与本地 Python/`pytest` 运行环境，且均限定只操作各自目录。

### 3. 统一独立验收
两组完成后，使用同一命令分别执行第三方验收测试集，并统计各自代码量（LOC）与自测通过数：

```powershell
pytest -v --rootdir=<scratch_dir> -o python_files=accept_*.py <scratch_dir>/accept_suite.py --arm-dir <arm_dir>
```

### 4. 精确采集指标与成本核算
- **主模型指标**（读取各自独立子代理会话的 `transcript.jsonl`，汇总所有 `PLANNER_RESPONSE` 记录）：
  - **总墙钟耗时**：首尾步骤 `created_at` 时间戳差值。
  - **轮次与精确 Token**：逐轮累加 `input_tokens`（未缓存输入）、`cache_read_tokens`（缓存读取）、`output_tokens`（推理与输出），可按需拆分为“核心工作轮”与“等待/轮询轮”。
- **子代理指标**（直接取 `gemini-go` MCP 返回的汇总统计）：
  - `tokens`（`prompt`、`completion`、`cache_hit`）、`wall_seconds`、`worker_compute_seconds`、`parallel_speedup`、监工耗时与 `auto_fix_rounds_used`。
- **费用换算公式**（按百万 Token 官方 API 单价）：
  - **Gemini 主模型费用**：
    $$\text{Cost}_{\text{Gemini}} = \frac{\text{uncached\_in}}{10^6} \times P_{\text{in}} + \frac{\text{cache\_read}}{10^6} \times P_{\text{cache}} + \frac{\text{output}}{10^6} \times P_{\text{out}}$$
  - **OpenCode Go 子代理费用**（`miss = prompt - cache_hit`）：
    $$\text{Cost}_{\text{Subagent}} = \frac{\text{miss}}{10^6} \times P_{\text{miss}} + \frac{\text{cache\_hit}}{10^6} \times P_{\text{hit}} + \frac{\text{completion}}{10^6} \times P_{\text{out}}$$
  - **参考单价（USD / 1M tokens）**：

| 模型 | 未缓存输入 | 缓存命中读取 | 输出 |
| --- | ---: | ---: | ---: |
| Gemini 4 Neon | \$3.00 | \$0.15 | \$15.00 |
| Gemini 4 Helium | \$1.50 | \$0.075 | \$7.50 |
| DeepSeek V4.1 Flash（Off-Peak） | \$0.15 | \$0.003 | \$0.60 |
| DeepSeek V4.1 Flash（Peak 2×） | \$0.30 | \$0.006 | \$1.20 |

### 5. 实验后清理
1. 删除临时基准目录（`_ab_bench/`）。
2. 调用 `get_mutation_recovery` 确认工作区待确认变更日志为空（`pending: []`）。

---

## 参考基线（`flowledger` 13 文件项目，Gemini 4 Neon XHigh）

| 指标 | 对照组 A（纯 Neon） | 实验组 B（`gemini-go v0.2.1` DAG + 监工） | 变化 |
| --- | --- | --- | --- |
| 交付规模 / 独立验收 | 13 文件 / 3,571 LOC / 5/5 passed | 13 文件 / 3,705 LOC / 5/5 passed | 同等质量，0 手改 |
| 总墙钟耗时 | 6m 08s（368s） | 14m 53s（893s，Worker 并行加速 2.35×） | +8m 45s |
| Gemini Neon 轮次 / 输出 | 6 轮 / 60,421 tokens | 11 轮 / 18,382 tokens | 输出 **-69.6%** |
| Gemini Neon 费用 | \$1.2090 | \$0.5262 | **-56.5%** |
| DeepSeek V4.1 Flash 费用 | \$0.0000 | \$0.2133（Off-Peak）/ \$0.4267（Peak 2×） | 2.26M tokens（82% 缓存命中） |
| **综合总费用（Off-Peak / Peak）** | **\$1.2090** | **\$0.7395 / \$0.9528** | **-38.8% / -21.2%** |

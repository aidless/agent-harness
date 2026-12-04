# 五问：agent-harness（2026-12-04）

题面：`.agent-memory/prompts/five-questions.md`。本轮改动：新增 CI（`8044124`，`.github/workflows/tests.yml`，matrix 3.10/3.12）。
底物：`git log -1 --oneline` → `8044124 ci: 加 GitHub Actions（pytest，3.10/3.12）`；`git status --porcelain` → 两条他人未提交改动（`M agent_harness/config.py` 等），本轮**未动**。

## verifier（本轮实跑）

- `python3 -m pytest -q` → `112 passed in 8.95s`（本地，含他人未提交的 4 个新测试文件）；`/tmp/harness-clone2` 干净克隆 → `108 passed`。
- `python3 examples/scripted_demo.py` → `RESULT: PASS`，端到端 `5.60s`（其中 ~4s 是 demo 自己的 verify 命令跑 pytest 子进程）。
- `git ls-files "*.py" | xargs wc -l` → `3,611` 行；包内最大模块 `agent.py` 375 行、`serve.py` 347 行，`3,555` 行是包本体 + 测试。
- 新增 CI：`ls .github/workflows` → `tests.yml`（本轮第一个 workflow）。

## 第 1 条：性能 100 倍

**不采纳。** 基线：108 条测试 `8.95s`，端到端 demo `5.60s`，其中大头是**验证子进程**（`verify_command` 跑 pytest，~4s）。这是“agent 说自己做完了 → 独立验证”的成本，优化掉它等于取消 verify gate，与项目卖点相反。真实耗时在模型推理（外部 API），不在 harness 循环——100 倍在 harness 侧没有量纲。

## 第 2 条：删掉一半代码

**不采纳（3,611 行里没有一半是死代码）。** 结构：`agent.py` 375（循环/工具调用/验证门）+ `serve.py` 347（WebSocket 会话）+ `config.py` 120 + `context.py` 145（压缩）+ `llm.py` 153（重试/退避）+ `trace.py`/`tools.py`/`checkpoint.py`/`bench.py`。每个模块都有对应测试（112 条）。可删候选只有 `bench.py`（147 行，跑延迟基准）——但它是 README 里“怎么量延迟”的入口，删了断复现链，**不采纳**。

## 第 3 条：边界与漏洞

| 类 | 复现 | 结论 |
|---|---|---|
| 未知配置键 | YAML 写 `max_step: 3`（少个 s），`Config.from_yaml` 用 `if k in known` 静默丢弃 → 实际仍用默认 `max_steps=20` | **真问题**：拼错键不报错，用户以为设了上限。建议 `raise ValueError(f"unknown config key: {k}")` |
| 类型错误 | YAML 写 `max_steps: ten` → 原样存成字符串，直到循环里做比较才 `TypeError` | **真问题**：加载期不校验类型，错误点离现场远 |
| workdir 不存在 | `make_tools("/tmp/definitely-not-exists-xyz")` 不抛；真正执行 bash 时 `FileNotFoundError` 被 `_execute` 的 `except (ToolError, TypeError, OSError)` 接住 → `[tool error: ...]` | 安全，已实测 |
| 路径越界 | `_resolve` 对 `../` 抛 `ToolError: path escapes workdir` | 已处理，有测试 |
| trace 父目录不存在 | `Tracer.__init__` 先 `mkdir(parents=True)` | 安全 |
| `_parse_args` 坏 JSON | 返回 `{}` → 调用工具时缺参 → `TypeError` → `[tool error: ...]` | 安全，但错误消息是 Python 的，不友好 |

修与不修：上述前两条为**真发现**，但 `agent_harness/config.py` 正被另一会话修改（`git status` 显示 `M`），本轮只记录不改，避免覆盖并发改动。

## 第 4 条：无限时间重审

**核心不动。** 最贵的决定：**验证门（`verify_command`）在 Agent 循环内部同步执行，且失败会把输出喂回模型**（`max_verify_rounds=2`）。代价是每轮多一次子进程与一次模型回合；收益是“agent 自称完成”不被信任。这是本项目与玩具 harness 的分界线。

若重做：把 verify 结果（命令、退出码、输出摘要）写进 trace 的 `verify` 事件——看代码已有 `verify` 事件类型，但**输出截断策略**未在文档写明。迁移成本低，回滚点：trace 字段可加不可删。

## 第 5 条：打磨

1. 配置：未知键报错 + 类型校验（见第 3 条），需等并发会话落盘后再动，**待办**（阻塞原因已写明）。
2. CI 首个 workflow 已加（`8044124`）；后续可加 ruff 门（现 63 条，先自动修再进门）。→ 待办。
3. `_parse_args` 坏 JSON 的错误消息来自 Python `TypeError`，可换成人话 `[bad arguments: ...]`。→ 待办（低优先）。

## 待办 / 未做

- [ ] `Config.from_yaml` 未知键报错 + 字段类型校验（**阻塞：config.py 有并发未提交改动**）。
- [ ] ruff 63 条：先 `--fix` 安全项，再逐条裁决。
- 未测量：真实模型（qwen3:8b）下的端到端延迟与 token——本机无模型服务在跑，不冒充已测。

## 一句话

**最值得先做的是配置校验**——拼错一个键静默变默认值，是这个仓最容易让使用者“以为设了、其实没设”的地方。

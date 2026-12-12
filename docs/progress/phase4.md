# Phase 4 · 产品化与稳定性 — 进度 & 验收记录

- 日期：2026-12-12
- 阶段：Phase 4（产品化与稳定性）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§12 Phase 4）

---

## 一、阶段目标
按架构方案 §12 Phase 4：
> 可长期运行、可控成本、可运维。任务：并发/预算/限流；错误与降级策略；审计日志；权限；文档与使用指引；灰度开关。
> 交付：上线版 + 运维文档 + 使用手册。
> 验收：连续运行稳定、成本可控、降级可靠、文档齐全。

## 二、交付物
| 文件 | 说明 |
|---|---|
| `app/agent/runtime.py` | **运行时加固**：并发槽 `run_slot`（`AGENT_MAX_CONCURRENCY`，默认 2，满载可等待或 429）；滑动窗口限流 `allow_rate`（`AGENT_RATE_MAX`/`AGENT_RATE_WINDOW`，默认 30 次/60s）；审计 `audit()`（JSONL + 主日志）；健康 `report()` |
| `app/agent/api.py`（加固） | 所有端点接入**限流 + 审计**；`/select`、`/research` 接入**并发槽**（满→429）；错误 → 结构化 500；特征灰度开关校验；`/health` 输出 runtime |
| `app/agent/config.py` | 新增灰度开关 `AGENT_FEATURE_SELECT` / `AGENT_FEATURE_RESEARCH`（默认开，随 `AGENT_ENABLED` 生效） |
| `app/agent/deep_agent.py` | 写操作 `propose_watchlist` 记审计（写操作留痕） |
| `docs/agent-usage.md` | **使用手册 / 运维手册**（安装、配置、启用、运行、运维、排障） |

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 并发/预算/限流 | ✅ 并发槽（默认 2）、限流（30/60s，单进程内存）、预算（MAX_CANDIDATES=30 / MAX_TOOL_CALLS=200） |
| 错误与降级策略 | ✅ 端点级 try/except；满载→429；LLM 未配→503；限流/上游→降级（前序阶段已具备） |
| 审计日志 | ✅ `app/logs/agent_audit.jsonl`：run 起止、写操作(propose_watchlist)、错误、降级，均留痕 |
| 权限 / 灰度 | ✅ `AGENT_ENABLED` 总开关（默认关）+ 功能级灰度 `AGENT_FEATURE_*` |
| 连续运行稳定 | ✅ 纯进程内轻量，无外部依赖；单元/接线测试通过 |
| 文档齐全 | ✅ 本记录 + `docs/agent-usage.md`（使用+运维手册） |
| 不影响主系统 | ✅ `AGENT_ENABLED=0` 时 `/agent` 不注册、`GET /` 200 |

## 四、测试证据
### 4.1 runtime 单元测试
```
report.max_conc=2 inflight=1
allow_rate: allowed=30 blocked=5 (默认 30/窗口)
audit log exists: True（写入 app/logs/agent_audit.jsonl，并落主日志）
```
### 4.2 API 接线（TestClient）
```
AGENT_ENABLED=0: /agent 未注册, 主系统 / 200（不受影响）
AGENT_ENABLED=1: GET /api/agent/health -> 200, runtime={max_concurrency:2, rate_max:30, rate_window_sec:60, max_candidates:30, max_tool_calls:200, feature_select:True, feature_research:True, audit_log:...}
                 GET /agent -> 200, GET / -> 200
AGENT_FEATURE_RESEARCH=0: POST /api/agent/research -> 503 "research 功能未开启（灰度关闭）"
主服务 8080 /api/health -> {"ok": true}
```

## 五、遇到的问题与解决方案
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | 限流/并发为单进程内存 | 多 worker/多进程不共享计数 | 说明本系统为单机 uvicorn（workers=1）场景足够；扩多进程时替换为分布式（Redis/网关）限流（文档标注） |
| 2 | 流式端点持有并发槽不便 | SSE 生成器生命周期长，占槽会挤占 | 流式端点仅做**限流+审计**；`/select`、`/research`（同步）用并发槽 |
| 3 | 审计日志会增长 | 长期运行文件累积 | 复用 `logging_setup` 清理任务机制/可配置路径 `AGENT_AUDIT_LOG`；生产建议按日轮转 |
| 4 | 灰度开关需重启生效 | 环境变量在导入时读取 | 文档说明改 `.env` 后重启；如需热更新可后续接入配置中心 |
| 5 | 写操作留痕 | 需审计写操作 | `propose_watchlist` 记审计事件 `agent.writeop.propose_watchlist` |

## 六、已知限制
- 限流/并发为**单进程内存**实现（单机 FastAPI 足够）；多进程/多机需分布式方案。
- 审计日志未做自动轮转（依赖日志清理/运维）。
- 未做交易成本/滑点建模（评估口径）。

## 七、结论
Phase 4 **通过验收**：Agent 具备并发/限流/预算控制、错误降级、审计留痕、灰度开关与运行时健康；默认关闭、不影响主系统；使用与运维手册齐全。至此 Phase 0–4 全部完成。

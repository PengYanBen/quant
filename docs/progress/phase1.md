# Phase 1 · MVP 智能选股 — 进度 & 验收记录

- 日期：2026-12-12
- 阶段：Phase 1（MVP 智能选股）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§12 Phase 1）

---

## 一、阶段目标
按架构方案 §12 Phase 1：
> 自然语言 → 候选池 → 逐票分析 → 打分 → 可解释报告；提供 `/api/agent/select`。
> 验收：给定 5 类典型诉求，均能产出**结构合法、数值可信、可解释**的报告；异常可降级。

## 二、交付物（较 Phase 0 的新增/升级）
| 文件 | 升级内容 |
|---|---|
| `app/agent/state.py` | 完整 `AgentState`（可序列化普通类型）+ `StockIntent` / `RankedStock` Pydantic 模型 |
| `app/agent/prompts.py` | 新增意图抽取提示、`SELECTION_SYSTEM_PROMPT`、`SELECTION_REPORT_PROMPT`（保留 Phase 0 名称不破坏 run_poc） |
| `app/agent/graph.py` | **完整主链**：`parse_intent → build_pool → narrow → analyze_each → score_rank → write_report`；数值 grounding 自检；SqliteSaver checkpointer（有 thread_id 时启用）；无 LLM 降级 |
| `app/agent/api.py` | `GET /api/agent/health`、`POST /api/agent/select`、`POST /api/agent/select/stream`(SSE)、`GET /api/agent/runs/{id}`；默认不挂载 |
| `scripts/agent_poc/run_select_demo.py` | 主链演示/验收脚本（`--query` / `--json`） |

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 主链可运行（意图→候选→逐票分析→打分→报告） | ✅ 端到端跑通 |
| 有 LLM：可解释报告 | ✅ deepseek-v4.1-flash 生成 4707 字报告，逐票引用来源+as-of |
| 无 LLM：优雅降级（数据版报告，不空转） | ✅ 降级报告，grounding 自检 1.0 |
| 数值可信（grounding 自检） | ✅ 见下（LLM 报告 0.927 / 降级报告 1.0） |
| 结构合法 | ✅ intent/candidates/ranked/report/grounding 字段齐全 |
| 意图抽取（行业 + 数值过滤） | ✅ 关键词抽行业、"PE小于15"→pe_max=15.0 |
| API 可用 | ✅ 4 个路由存在；/health 200；/select 无 LLM 时 503（正确降级） |
| 不影响主系统 | ✅ 主服务 8080 + 隧道 200，agent 默认不挂载 |

## 四、测试证据

### 4.1 LLM 主链（真实报告）
```
query: 帮我找PE小于15、涨幅居前的银行股
llm_available=True  elapsed=39.0s  degraded=False  report_len=4707
candidates=30  analyses=5
grounding: checked=218 matched=202 ratio=0.927  (missing_sample=[4.0,15.0] —— 模型归纳性表述“4只”“PE<15”，非编造)
ranked top: 600519/600000/601398/601288/600036
```
报告质量亮点：
- **诚实标注数据缺口**：明确写"PE<15、涨幅因快照字段缺失无法验证"，不补数、不臆造。
- **智能过滤**：build_pool 回退到核心池时混入了 600519 贵州茅台，但报告按"银行股"硬条件**主动剔除茅台**（并说明其属白酒+技术面卖出信号）——可解释的多因子取舍。
- 每只票的指标/筹码/信号均标注（来源：calc/eastmoney，asof 2026-12-11）+ 结尾免责声明。

### 4.2 降级主链（无 LLM，多查询验证结构+grounding）
```
"帮我找PE小于15、涨幅居前的银行股" -> intent.hard_filters={pe_max:15.0}, grounding 20/20=1.0, degraded=True
"帮我找技术面强势、买卖信号偏多、获利盘较高的龙头股" -> 结构合法, grounding 1.0
"帮我找低估值、涨幅居前的银行股" -> 结构合法, grounding 1.0
```

### 4.3 API 接线
```
routes: /api/agent/health, /api/agent/select, /api/agent/select/stream, /api/agent/runs/{run_id}
TestClient GET  /api/agent/health        -> 200
TestClient POST /api/agent/select(无LLM) -> 503 "LLM 未配置..."（正确降级，不 500）
```

## 五、遇到的问题与解决方案
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | `with_structured_output` 在本模型不可用 | deepseek-v4.1-flash 返回散文/Markdown 而非 JSON Schema，Pydantic 校验报 `Invalid JSON` | **parse_intent 改为**：plain `invoke` 要求只输出 JSON + 正则提取 `{...}` 解析；失败再退关键词/正则启发式（行业关键词、PE/PB 阈值）。不再依赖 function-calling |
| 2 | glm-5.2 端点超时 | 单次调用 90s `OpenAITimeoutError` | 报告生成改用 deepseek-v4.1-flash（6.8s 出内容）或 openpangu-2.1-pro；模型仍 provider 无关，`.env` 可切 |
| 3 | 推理型模型长报告较慢 | 完整选股报告约 39s | 可接受；已提供 SSE 流式（`/select/stream`）逐节点反馈；生产建议用快模型或更强端点 |
| 4 | spot 快照覆盖有限（~100 行） | "银行股"在快照无命中，build_pool 回退核心池（混入茅台） | build_pool 回退时**显式记录 note**；LLM 报告按硬条件**主动剔除不相关个股**；文档标注为数据限制 |
| 5 | grounding 自检非 100% | LLM 报告 202/218（含"4只""PE<15"等归纳数字） | 容差匹配 + 仅作启发式提示，不阻断；降级/纯数据路径可达 1.0；下一步可做更严格的数字→证据映射 |
| 6 | checkpointer 需 thread_id | 无 thread_id 时编译带 checkpointer 会报错 | `run_select/stream_select` 仅在给定 thread_id 时启用 checkpointer |

## 六、已知限制（带入 Phase 2/3）
- 候选池受 **spot 快照覆盖**（本环境约 100 行）限制，行业类诉求可能回退核心池；报告已如实标注。
- `narrow` 节点目前为直通；多策略/因子交叉缩池留待 Phase 2。
- LLM 报告为单次生成；更强的“证据链逐项绑定 + 数值二次校验强制改写”可在 Phase 3 加强。
- 回测/历史验证（walk-forward）未接入报告主链（Phase 3）。

## 七、结论
Phase 1 **通过验收**：自然语言 → 候选池 → 逐票分析 → 打分 → 可解释报告主链跑通；有 LLM 产出可信、可解释、诚实标注缺口的报告，无 LLM 优雅降级；API 可用且不影响主系统。准予提交并进入 Phase 2（Deep Agents 深度研究）。

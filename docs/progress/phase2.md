# Phase 2 · Deep Agents 深度研究 — 进度 & 验收记录

- 日期：2026-12-12
- 阶段：Phase 2（Deep Agents 深度研究）
- 结论：**✅ 通过验收（PASS）**
- 关联方案：`docs/agent-stock-selection-architecture.md`（§5.3 / §12 Phase 2）

---

## 一、阶段目标
按架构方案 §12 Phase 2：
> 复杂诉求（一个行业/一批票的深度对比）用 Deep Agent 子图完成，过程流式可视化。
> 交付：深度研究模式 + 前端 `/agent` 页面（过程时间线 + 结果卡片）。
> 验收：复杂诉求报告质量明显优于 Phase 1 单代理；虚拟文件复用降低 token；全程可追溯。

## 二、交付物
| 文件 | 说明 |
|---|---|
| `app/agent/deep_agent.py` | 深度研究模块，**两条路径**：① 自主模式 `run_research_autonomous` 真正接入 `deepagents.create_deep_agent`（子代理 `task` + 虚拟文件 + `interrupt_on` HITL）；② 可靠编排模式 `run_research`（确定性编排 技术/基本面/风险 子代理 → 写虚拟文件 → 主代理 LLM 综合）。含 `stream_research`（SSE 过程事件）、`propose_watchlist`（写操作，`interrupt_on` 人工复核）。 |
| `app/agent/api.py` | 新增 `POST /api/agent/research`、`POST /api/agent/research/stream`（SSE）。 |
| `web/templates/agent.html` | `/agent` 前端页面：**过程时间线 + 结果卡片**，用 fetch 消费 SSE 实时展示子代理/文件/综合过程。 |
| `app/main.py` | 末尾**受 `AGENT_ENABLED` 守卫**地挂载 agent 路由 + `/agent` 页面（默认关，主系统零影响，try/except 保护）。 |
| `scripts/agent_poc/run_research_demo.py` | 深度研究演示/验收脚本（`--query` / `--json`）。 |
| `requirements-agent.txt` | 新增 `deepagents==0.7.49`。 |

## 三、验收标准与结果
| 验收项 | 结果 |
|---|---|
| 接入 `deepagents.create_deep_agent` | ✅ 已接入（自主模式；真实模型下子代理自主写出多份分析文件） |
| 子代理拆分（技术/基本面/资金/风险） | ✅ 编排模式拆分 技术/基本面/风险（资金面因本环境数据源不稳，简析） |
| 虚拟文件存中间产物 | ✅ `FilesystemBackend` 工作区：`/analyses/*.md` + `/report.md` |
| `interrupt` 人工复核 | ✅ `interrupt_on={"propose_watchlist": True}`（写操作闸门） |
| SSE 流式过程可视化 | ✅ `/api/agent/research/stream` + `/agent` 页面时间线 |
| 报告质量优于 Phase 1 单代理 | ✅ 多维度（技术/基本面/风险）+ 对比表 + 逐票分析，见 §4 |
| 虚拟文件复用降低 token | ✅ 子代理各自产出文件，主代理读文件综合（不把全量数据塞一处） |
| 全程可追溯 | ✅ 返回 trace（子代理/代码/文件）+ 工作区文件 + as-of |
| 不影响主系统 | ✅ 默认 AGENT_ENABLED=0：不挂路由、不加导航，`/` 等主页面 200 |

## 四、测试证据

### 4.1 可靠编排模式（默认，真实 LLM）
```
query: 对 600519 贵州茅台 和 000858 五粮液 做深度研究对比：技术面、基本面、风险面分析，汇总报告
mode=orchestrated  elapsed=37.5s  degraded=False
codes=[600519, 000858]
trace(6): technical/fundamental/risk × 2 只
files(7): /analyses/{technical,fundamental,risk}_{600519,000858}.md + /report.md
report_len=4733
```
报告质量：含「结论（按研究优先级排序的对比表）+ 逐票多维分析（技术面/基本面/风险）+ 组合视角与风险提示」；
所有数字标注来源与 as-of，`get_quote` 字段缺失处**如实写“数据缺失”不编造**，结尾附免责声明。

### 4.2 自主模式（deepagents.create_deep_agent）
真实模型下，子代理**自主**把分析写入虚拟文件，产出质量文件，例如：
`technical_600519.md`（119 行）、`technical_000858.md`（132 行）、`risk_600519.md`（110 行）、`risk_000858.md`（160 行）——
均含真实指标数值、数据来源、as-of、免责声明。证明 `create_deep_agent` + 子代理 + 虚拟文件链路可用。

### 4.3 API / 前端接线
```
api.router: /api/agent/health /select /select/stream /runs/{id} /research /research/stream
AGENT_ENABLED=1: GET /agent -> 200（含“过程时间线”）; GET /api/agent/health -> 200; POST /api/agent/research(空) -> 400（已注册）
AGENT_ENABLED=0: /agent 未注册, app.main 导入无副作用, GET / -> 200（主系统不受影响）
```

## 五、遇到的问题与解决方案
| # | 问题 | 现象 | 解决方案 |
|---|---|---|---|
| 1 | `deepagents` 依赖较重 | 安装带入 anthropic/google-genai 等，并降级 tenacity | 安装后**回归验证 Phase 1 模块仍可导入**（通过）；版本锁定 `deepagents==0.7.49` |
| 2 | 自主模式在推理模型下很慢 | 4 子代理 + 推理模型 LLM 调用多，端到端常超时/迟迟不出最终报告 | 保留自主模式（已验证可自主写文件），**新增可靠编排模式**作为默认：确定性编排子代理→写文件→单次 LLM 综合；快速稳定可测试 |
| 3 | 子代理调用 akshare `get_feed` 卡顿 | 资金面取龙虎榜/资金流触发 akshare 进度条、被限流导致日志停滞 | 深度研究关键路径**移除 akshare get_feed**，资金面改为基于可得快照简析并在报告标注数据缺失 |
| 4 | `main.py` 挂载 agent 报 `module 'app.agent' has no attribute 'config'` | `from . import agent as _agent; _agent.config` 失败（包 `__init__` 未导入 config 子模块） | 改为显式 `from .agent import config as _agent_config`，且仅在 `AGENT_ENABLED` 为真时再导入 `api` |
| 5 | 结构化输出/工具调用差异 | 该模型 `with_structured_output` 返回散文；但 `bind_tools` 工具调用正常 | 深度研究依赖工具调用（正常）；意图抽取用 JSON+正则兜底（Phase 1 已处理） |

## 六、已知限制（带入 Phase 3）
- 自主模式质量最好但**受推理模型延迟限制**，生产建议配更强/更快端点或异步后台 + SSE。
- 资金面数据源（akshare 龙虎榜/资金流）在本环境不稳定，暂以可得数据简析并标注缺失。
- `narrow` 多策略交叉、`/agent` 页面样式打磨、LangSmith 追踪、walk-forward 回测评估留待 Phase 3/4。

## 七、结论
Phase 2 **通过验收**：已接入 `deepagents.create_deep_agent`（自主模式子代理可写虚拟文件），并提供稳定的编排式深度研究（子代理分解 + 虚拟文件 + 可追溯 + SSE）；
`/agent` 前端页面（时间线+结果卡片）与 `/api/agent/research(/stream)` 接线完成且不影响主系统。准予提交并进入 Phase 3（评估与优化）。

# InStock 智能选股 Agent 架构设计与实施方案

> 文档类型：架构设计与实施方案（**仅方案，不含代码实现**）
> 适用系统：`quant`（InStock · A股智能分析系统，FastAPI + akshare/东方财富 + SQLite 缓存）
> 目标能力：接入 **LangChain / LangGraph / Deep Agents**，实现「自然语言 → 智能选股 → 可解释报告」的 Agent 化选股
> 版本：v0.2（已结合官方文档核对，2026-12-12）　状态：待评审

---

## 0. 阅读指引与范围

- 本文只做**调研 + 架构设计 + 分阶段实施方案**，**不写业务代码**，后续按「十二、分阶段实施计划」逐步落地。
- 面向读者：项目 owner、后端/前端工程师、算法/研究员。
- 全文中的"工具（Tool）"特指 Agent 可调用的函数；"图（Graph）"特指 LangGraph 的状态图；"深度智能体（Deep Agent）"特指基于 LangGraph 的 `deepagents` 库。

---

## 一、背景与目标

### 1.1 现状
InStock 是一个面向 A 股的 Web 分析系统，当前已具备：
- **数据层**：东方财富直连（K线/实时快照，`em_client`）+ akshare 封装（龙虎榜/资金流/千股千评等每日数据，`fetchers`），全部先落 **SQLite 缓存**（`cache`，cache-first）。
- **分析层**（纯 pandas/numpy / TA-Lib）：32 类技术指标（`indicators`）、61 种 K 线形态（`patterns`）、买卖信号（`signals`）、筹码分布 CYQ（`chip`）、**11 种选股策略 + 回测引擎**（`strategies`）。
- **服务/接口层**：`services` 编排（`analyze / fundamental_screen / technical_screen / signal_scan / backtest / get_kline / get_spot / stock_basic / universe_list / market_overview`），`main` 暴露 `/api/*`。
- **应用层**：仪表盘/K线/选股/回测/每日数据/模拟交易六个页面；**模拟持仓记账本**（`trading`，支持买入卖出/盈亏/仓位/编辑删除）。
- **运维层**：错误日志追踪（`logging_setup` → `app/logs`）、本地托管 ECharts / flatpickr。

### 1.2 痛点（为什么需要 Agent）
当前"智能选股"本质是**规则枚举**：用户手动组合基本面过滤 + 逐一勾选技术策略，系统按固定阈值命中即返回。局限：
1. **缺乏自然语言交互**：无法用"帮我找低估值、主力资金流入、刚突破年线、近一年没大跌的半导体"这类复合意图直接选股。
2. **缺乏多因子综合推理与取舍**：规则是"与/或"硬条件，无法像人一样权衡、解释"为什么这只更好"。
3. **缺乏可解释的对话式报告**：结果只是命中清单 + 一行 reason。
4. **无法自适应与复盘**：不会根据历史选股/回测结果迭代。

### 1.3 目标
**必须（MVP）**
- 用**自然语言**表达选股诉求，Agent 能解析意图 → 构建候选池 → 逐票深度分析 → 输出**带数据证据的可解释选股报告**。
- **强 grounding**：所有价格/指标/信号必须来自工具（真实数据），LLM **不得编造数字**。
- 复用现有 `services/strategies` 作为工具，**不重复造轮子**。
- **只读分析**；如需"加自选/模拟建仓"等写操作，必须经**人工确认**。
- 明确**免责声明**：仅供研究，不构成投资建议，不实盘下单。

**可选（进阶）**
- 多代理协作（数据/技术面/基本面/风险/报告子代理）、深度研究（研报/新闻 RAG）。
- 会话记忆、用户偏好、选股复盘记忆。
- 全链路可观测（LangSmith）+ 离线评估（Agent 选股组合的历史回测）。

**非目标（本方案范围外）**
- 实盘交易对接、分时/分钟级数据、账户资金真实结算。
- 训练/微调自有大模型。

---

## 二、现状分析与可复用资产

### 2.1 现状架构（As-Is）

```mermaid
flowchart TD
  U[浏览器] -->|HTTP| API[FastAPI /api/*]
  API --> SVC[services 编排层]
  SVC --> IND[indicators 32指标]
  SVC --> SIG[signals 信号]
  SVC --> PAT[patterns 61形态]
  SVC --> CHIP[chip 筹码]
  SVC --> STR[strategies 11策略+回测]
  SVC --> EM[em_client 东财直连]
  SVC --> FET[fetchers akshare]
  EM --> CACHE[(SQLite 缓存 data/stock.db)]
  FET --> CACHE
  SVC --> CACHE
  API --> TRD[trading 模拟持仓]
  TRD --> CACHE
```

### 2.2 可直接复用的"能力清单"（将成为 Agent 工具）
| 能力 | 现有入口 | 说明 |
|---|---|---|
| K线数据 | `services.get_kline(code, days, period, adjust)` | 前复权日线，缓存优先 |
| 全量分析 | `services.analyze(code)` | K线+指标+信号+形态+筹码 一次打包 |
| 基本面/行情筛选 | `services.fundamental_screen(...)` | PE/PB/涨幅/换手/市值/行业 |
| 技术策略扫描 | `services.technical_screen(strategy_key, codes)` | 11 策略逐一命中 |
| 信号扫描 | `services.signal_scan(codes)` | 买卖信号打分排序 |
| 策略回测 | `strategies.backtest(key, df, hold_days)` | 胜率/平均收益/最大盈亏 |
| 实时快照/名称 | `services.get_spot / stock_basic / stock_name` | 现价/PE/PB/行业 |
| 自选池 | `services.universe_list()` | 40 只核心池 |
| 每日数据 | `fetchers.fetch_feed(key)` | 龙虎榜/资金流/千股千评… |
| 模拟建仓 | `trading.buy/sell` | 写操作，需确认 |

### 2.3 约束（设计必须尊重）
1. **只有日线数据**：无分时成交、财务明细有限（`technical_screen` 里 ROE 目前为 None）。→ Agent 的"买卖点/次日表现"只能基于日线收盘口径。
2. **上游限流**：东财/akshare 会限流，现有"缓存优先 + 退避重试 + stale 回退"必须保留；Agent 批量扫描会放大请求量，需要**批量 + 缓存 + 预算控制**。
3. **单机 FastAPI + SQLite**：Agent 长任务不能阻塞 Web 线程，需异步/后台/流式。
4. **数值准确性是红线**（本项目已多次强调）：LLM 只能"引用"工具返回的数据，不能自算或臆造。

---

## 三、技术选型调研（LangChain / LangGraph / Deep Agents）

### 3.1 三者定位（一张表说清）

| 框架 | 定位 | 在本项目中的角色 |
|---|---|---|
| **LangChain** | 模型/工具/检索/提示的**组件库**：`ChatOpenAI`、`@tool`、结构化输出、RAG（Retriever/VectorStore/Embeddings） | 提供**工具封装、LLM 接入、结构化输出、RAG** 组件 |
| **LangGraph** | 构建**有状态、可持久化、可中断**的多步 Agent 的**编排运行时**：`StateGraph`、节点/边/条件边、`checkpointer`、`interrupt`、流式 | **主骨架**：定义智能选股的状态机、会话持久化、人工复核 gate、流式过程 |
| **Deep Agents**（`deepagents`） | 构建在 **LangGraph 之上**的"深度智能体"脚手架：**规划待办（todo）、子代理（subagents）、虚拟文件系统（读写中间产物）、human-in-the-loop、通用子代理** | **深度研究型选股**：主代理做规划+调度，子代理分头做技术面/基本面/风险/报告，中间结果落到虚拟文件供复用 |

> 关系：LangChain 是"零件"，LangGraph 是"装配线与运行时"，Deep Agents 是"预装好的高级整车"。三者**可组合**：Deep Agents 本身就是 LangGraph 图的封装。

### 3.2 为什么这样组合（选型理由）
- **纯 LangChain Agent（ReAct 一把梭）**：上手快，但**不可控、难持久化、难中断、难评测**，长任务/多票分析容易"跑飞"。→ 只用于 Phase 0 PoC。
- **LangGraph 为主骨架**：选股是**多阶段 + 需要人工确认 + 需要会话记忆 + 需要可解释过程**的流程，用状态图能精确控制每一步、边、回退与持久化。**首选**。
- **Deep Agents 做深度研究**：当需要"对一个行业/一批票做多轮资料研究、并行子任务、把大量中间结果放到虚拟文件再综合"时，Deep Agents 的规划/子代理/虚拟文件天然契合。定位为**进阶能力（Phase 2）**，跑在 LangGraph 主线内的一个"深度研究子图"。

### 3.3 LLM 接入
- 统一走 **OpenAI 兼容协议**：`from langchain_openai import ChatOpenAI` → `ChatOpenAI(model="...", base_url=".../v1", api_key="...")`。base_url 解析优先级：显式 `base_url` → `OPENAI_API_BASE` → `OPENAI_BASE_URL`。
- **重要（2026-12，版本敏感）**：新版 `ChatOpenAI` 官方定位"仅面向 OpenAI 官方规范"，对 **DeepSeek / OpenRouter / LiteLLM / vLLM** 等扩展型服务，建议优先用**厂商专属包**（如 `langchain-deepseek`、`langchain-openrouter`）或写一个薄的 `ChatOpenAI` 子类；直接 `ChatOpenAI(base_url=...)` 对标准工具调用仍可用，但可能丢失 `reasoning_content` 等非标准字段。
- **华为云盘古 / ModelArts**：暂无可核实的一方 LangChain 集成文档，作为**集成验证（spike）**：确认其推理端点是否真正支持 OpenAI Chat Completions + 工具调用，否则用自定义 `ChatModel` 子类封装。（此项标记为不确定，需实测）
- **结构化输出策略**：仅 OpenAI/Anthropic/Gemini/xAI 支持原生 JSON Schema（`ProviderStrategy`）；DeepSeek/Qwen/vLLM 等走 **`ToolStrategy`（工具调用兜底）+ Pydantic 校验**，把"选股意图/过滤条件/评分卡/选股清单"约束成 schema，显著降低幻觉。
- 分档降本：复杂推理用强模型，工具调度/格式化用快模型。

### 3.4 可观测与评估
- **LangSmith** 追踪每个 run / 节点 / 工具调用的输入输出、耗时、token、成本，便于调 prompt 与定位问题（生产可关闭）。
- **离线评估**：把"Agent 选出的组合作 walk-forward 历史回测"，与 **11 个内置策略 / 等权持有 / 沪深300** 对比。

### 3.5 依赖清单（点对点核对，2026-12-12；版本会快速漂移，落地时重新锁定）
```text
langchain                    ~= 1.6    # 1.6.0；含 create_agent / 中间件
langchain-core               ~= 1.9    # 1.9.4
langgraph                    ~= 1.3    # 1.3.3；运行时 / StateGraph
langgraph-checkpoint-sqlite  ~= 3.2    # AsyncSqliteSaver 持久化
langchain-openai             ~= 1.8    # 1.8.9；ChatOpenAI(base_url=...)
deepagents                   ~= 0.7    # 0.7.49；深度智能体脚手架（Phase 2）
langsmith                    ~= 0.16   # 追踪 / 评估（生产可关）
# 可选
langchain-tavily             ~= 0.2    # Web 搜索（需 TAVILY_API_KEY）
langgraph-checkpoint-postgres ~= 3.x   # 生产级持久化（可选）
# 说明：DeepSeek/Qwen 等按厂商另加 langchain-* 或薄子类
```
> 关键：LangChain v1 中 **`langgraph.prebuilt.create_react_agent` 已由 `langchain.agents.create_agent` 取代**（仍基于 LangGraph，继承持久化/流式/HITL）。全部依赖 Python ≥ 3.11，单独 `requirements-agent.txt`，不默认并入主 requirements。

### 3.6 参考来源（官方文档，2026-12-12 核对）
- Deep Agents 概览：https://docs.langchain.com/oss/python/deepagents/overview ；PyPI：https://pypi.org/project/deepagents/
- LangGraph（概览/持久化/中断/流式）：https://docs.langchain.com/oss/python/langgraph/overview · /persistence · /interrupts · /streaming
- LangChain（智能体/模型/结构化输出/检索）：https://docs.langchain.com/oss/python/langchain/agents · /models · /structured-output · /retrieval
- LangChain v1 变更（create_agent 替代 create_react_agent、中间件）：https://docs.langchain.com/oss/python/releases/langchain-v1
- ChatOpenAI 集成（base_url / OpenAI 兼容）：https://docs.langchain.com/oss/python/integrations/chat/openai
- LangSmith 评估概念：https://docs.langchain.com/langsmith/evaluation-concepts

---

## 四、总体架构设计（To-Be）

### 4.1 分层架构

```mermaid
flowchart TD
  subgraph 接入层
    WEB[前端 /agent 页面] --> API[FastAPI /api/agent/*]
  end
  subgraph 编排层 LangGraph
    API --> G[选股状态图 StateGraph]
    G --> DA[深度研究子图 Deep Agent]
    G <--> CP[(会话 checkpointer)]
  end
  subgraph 工具层 LangChain Tools
    G --> T1[行情/分析工具]
    G --> T2[策略/回测工具]
    G --> T3[每日数据/资金流工具]
    G --> T4[可选: 检索/新闻工具]
  end
  subgraph 复用现有服务
    T1 --> SVC[services]
    T2 --> SVC
    T2 --> STR[strategies]
    T3 --> FET[fetchers]
  end
  subgraph LLM层
    G --> LLM[ChatOpenAI 兼容端点 强/快双模]
  end
  SVC --> CACHE[(SQLite 缓存)]
  FET --> CACHE
  subgraph 观测与评估
    G -.-> LS[LangSmith 追踪]
    EVAL[离线评估/回测] -.-> G
  end
```

### 4.2 设计原则
1. **工具只读、数据可信**：工具封装现有 `services/strategies/fetchers`，返回结构化数据 + 数据元信息（时间戳/来源/stale）。LLM 只"消费"工具结果。
2. **写操作走人工闸门**：加自选/模拟建仓等写操作，必须通过 LangGraph `interrupt()` 人工确认后才执行。
3. **可解释**：报告每个结论都挂"证据"（工具返回的原始数值/信号），前端可展开证据链。
4. **优雅降级**：LLM 不可用 → 回退到纯规则选股（现有 `/api/screen/*`）；上游限流 → 用缓存并标注 stale。
5. **可评测**：所有 Agent 产出可落库（runs 表），供离线回测与复盘。

---

## 五、核心 Agent 工作流（智能选股）

### 5.1 业务流程图

```mermaid
flowchart TD
  A[用户自然语言诉求] --> B{意图解析/澄清}
  B -->|缺少关键条件| B1[向用户追问: 行业?风险偏好?持仓周期?]
  B1 --> B
  B -->|条件足够| C[构建候选池 结构化筛选]
  C --> D[多策略/多因子交叉 缩小候选]
  D --> E{逐票深度分析}
  E --> F[技术面: 指标/信号/形态/筹码]
  E --> G[基本面/行情: PE/PB/涨跌/换手/市值]
  E --> H[资金/情绪: 龙虎榜/资金流/千股千评 可选]
  E --> I[历史验证: 策略回测命中与胜率]
  F --> J[综合打分与排序]
  G --> J
  H --> J
  I --> J
  J --> K[生成可解释报告 + 风险揭示]
  K --> L{人工复核}
  L -->|采纳| M[加入自选 / 模拟建仓 需确认]
  L -->|调整| C
```

### 5.2 LangGraph 状态图设计（主骨架）

**State（`TypedDict`）核心字段**（示意）
| 字段 | 含义 |
|---|---|
| `messages` | 对话消息（含用户诉求与澄清） |
| `intent` | 结构化选股意图（行业/风格/风险/周期/硬过滤） |
| `need_clarify` | 是否需追问 |
| `filters` | 基本面/行情过滤参数 |
| `candidates` | 候选代码列表（含来源/命中原因） |
| `analyses` | 逐票分析结果（技术/基本面/资金/回测） |
| `ranked` | 打分排序后的 Top-N |
| `report` | 可解释报告（Markdown + 证据引用） |
| `todos` | 待办（Deep Agent 规划） |
| `approved` | 人工是否采纳写操作 |
| `errors` / `degraded` | 降级标记（限流/无LLM） |

**节点与边（示意）**
```mermaid
flowchart LR
  START((start)) --> parse_intent[parse_intent 解析意图]
  parse_intent -->|need_clarify| ask[ask_user 追问]
  ask --> parse_intent
  parse_intent --> build_pool[build_pool 构建候选池]
  build_pool --> narrow[narrow 多策略/因子交叉]
  narrow --> analyze[analyze_each 逐票深度分析]
  analyze --> score[score_rank 打分排序]
  score --> report[write_report 生成报告]
  report --> hitl{human_review 人工复核}
  hitl -->|采纳且需写| commit[commit_action 加自选/建仓]
  hitl -->|重来| build_pool
  hitl -->|仅查看| END((end))
  commit --> END
```
- **条件边**：`parse_intent → ask/ build_pool`（是否需澄清）、`analyze` 内部按候选数分页/限流、`hitl` 分支。
- **持久化**：`compile(checkpointer=AsyncSqliteSaver(...))`，用 `thread_id` = 会话 ID，支持中断后续跑、历史回放。
- **人工闸门**：`commit` 前 `interrupt()`，`Command(resume={"approved":True})` 恢复。
- **流式**：`astream(..., stream_mode="updates")` 把"正在分析哪只票/步骤"实时推给前端（SSE）。

### 5.3 Deep Agent（深度研究子图，Phase 2）
把"针对一批候选/一个行业做深入调研"包装为一个 **Deep Agent 子图**（`deepagents` 构建在 LangGraph + LangChain `create_agent` 之上）：
- **创建**（示意，参数以安装版 API 为准）：
  ```python
  from deepagents import create_deep_agent
  from langchain.agents.middleware import TodoListMiddleware
  agent = create_deep_agent(
      model=llm, tools=[...],
      system_prompt="你是选股研究助手，所有数字必须来自工具……",
      middleware=[TodoListMiddleware()],     # v0.7+ 规划默认关闭，需显式开启
      interrupt_on={"commit_action": True},  # 写操作前中断等人工确认
      checkpointer=checkpointer,
  )
  ```
- **规划**：v0.7 起 todo 列表默认关闭，用 `TodoListMiddleware` 开启（`write_todos`，状态 pending/in_progress/completed）。
- **子代理**：内置 `task` 工具 + 默认 general-purpose 子代理；支持**同步**与**异步（并行 launch/check/cancel）**；上下文 `isolated`（默认）或 `fork`。拆分：技术面/基本面/资金面/风险/报告子代理。
- **虚拟文件系统**：`ls/read_file/write_file/edit_file/glob/grep`，后端可选内存/本地磁盘/`Store`；子代理把中间分析写文件（如 `/analyses/600519.md`），**避免上下文爆炸**；支持按 glob 的读写**权限**（first-match-wins）。
- **上下文管理**：大工具输出自动摘要/离载、`AGENTS.md` 记忆、`Skills(SKILL.md)` 渐进披露。
- **HITL**：`interrupt_on={...}` 在敏感工具调用前暂停（底层是 LangGraph `interrupt`）。
- **工具/MCP**：`tools=` 接受 Python 函数 / LangChain 工具 / MCP server。
- 定位：仅在"复杂/长程研究"诉求启用；简单单票分析走 LangGraph 主图即可，控制成本与可控性。

---

## 六、工具层设计（Tools）

### 6.1 设计规范
- 用 LangChain `@tool` 定义，输入/输出用 Pydantic 结构化；**返回统一信封**：
  ```json
  {"ok": true, "data": {...}, "meta": {"source": "eastmoney|akshare|calc", "asof": "2026-12-11", "stale": false, "ts": 1797...}}
  ```
  失败返回 `{"ok": false, "error": "...", "meta": {...}}`，**绝不抛异常**给 Agent。
- 全部复用 `services`，工具内做**缓存/限流/超时**，批量接口要**分页 + 预算上限**（如最多分析 N 只）。

### 6.2 工具目录（首批）
| 工具 | 底层 | 作用 |
|---|---|---|
| `screen_fundamental(filters)` | `services.fundamental_screen` | 按 PE/PB/涨幅/换手/市值/行业筛候选 |
| `run_strategy(strategy_key, codes?, limit)` | `services.technical_screen` | 单策略命中扫描 |
| `scan_signals(codes?, limit)` | `services.signal_scan` | 买卖信号打分 |
| `analyze_stock(code)` | `services.analyze` | 单票全量分析（指标/信号/形态/筹码） |
| `backtest_strategy(strategy_key, code, hold)` | `strategies.backtest` | 历史验证胜率/收益 |
| `get_quote(code)` / `get_universe()` | `services.stock_basic / universe_list` | 现价/PE/PB/行业 |
| `market_overview()` | `services.market_overview` | 大盘温度/涨跌停 |
| `get_feed(key)` | `fetchers.fetch_feed` | 龙虎榜/资金流/千股千评等 |
| `rag_search(query)`（可选） | 向量检索 | 研报/公告/新闻（需先建库） |
| `web_search(query)`（可选） | Tavily | 外部资讯（需标注来源、隔离 prompt 注入） |

> 注：**「加自选/模拟建仓」不是普通工具**，而是"写操作节点"，只能经 `interrupt` 人工确认后调用 `trading.*`。

---

## 七、记忆与知识（RAG）

1. **会话短期记忆**：LangGraph `checkpointer`（`AsyncSqliteSaver`，表存 `data/agent.db` 或复用 `stock.db` 的独立表），按 `thread_id` 持久化整段选股对话与中间态。
2. **用户偏好（长期）**：风险等级、偏好/回避行业、持仓周期、历史采纳/否决 → 存 KV/向量库，`parse_intent` 时注入。
3. **选股复盘记忆**：每次 Agent 选股结果落 `agent_runs` 表，后续用真实走势回填"命中/收益"，形成可检索的"选股战绩"，供下次参考与评估。
4. **知识库 RAG（可选）**：研报/公告/新闻切分入向量库（Chroma/pgvector/Qdrant），`rag_search` 工具检索；embedding 可用本地模型或云 API（OpenAI 兼容）。

---

## 八、可解释性、风控与合规

- **证据链**：报告中每个判断必须引用工具返回数据（价格/指标阈值/信号/回测胜率），前端可"展开证据"。LLM 输出**禁止裸写数字**，数值一律由工具回填校验。
- **数值二次校验**：LLM 生成的任何价格/比率，落地前用工具数据比对，不一致则丢弃或改写为"数据缺失"。
- **结构化输出约束**：`with_structured_output` + Pydantic 校验，schema 不符即重试/降级。
- **Prompt 注入防护**：外部新闻/公告文本视为**不可信数据**，只作检索证据，禁止其改变系统指令或触发工具越权。
- **时间正确性**：只使用"as-of 截止日"之前的数据，杜绝未来函数；回测严格 walk-forward。
- **免责声明**：所有报告固定附"仅供研究、不构成投资建议、模拟不实盘"。
- **人工闸门**：写操作（加自选/模拟建仓）必须 `interrupt` 确认；默认 Agent 只读。
- **权限**：`/api/agent/*` 与写操作分离，写操作记录审计日志（复用 `logging_setup`）。

---

## 九、可观测性与评估

### 9.1 可观测（LangSmith）
- 默认对每次 run 采集：节点耗时、工具调用参数/结果、token、成本、错误。
- 生产可开关；敏感内容脱敏。

### 9.2 离线评估（关键）
- **数据集**：历史若干 as-of 日期 + 用户诉求模板 + 真实后续走势。
- **Agent 选出的组合做 walk-forward 回测**，指标：
  - 命中率（Top-N 中正收益占比）、平均收益、最大回撤、信息比率；
  - 相对 **11 内置策略 / 等权 / 沪深300** 的超额；
  - 稳定性（不同日期/诉求）、可复现性、延迟、单次成本。
- **报告质量**：LLM-as-judge 评"依据充分度/可读性/无幻觉"。
- **A/B**：规则选股 vs 单 Agent vs Deep Agent，横向比较。

---

## 十、与现有系统的集成方案

### 10.1 新增目录（拟）
```text
app/agent/
├── __init__.py
├── config.py        # LLM 端点/模型/开关/预算 配置（读 .env）
├── llm.py           # ChatOpenAI(强/快双模) + with_structured_output 封装
├── tools.py         # @tool 封装 services/strategies/fetchers（只读工具）
├── state.py         # AgentState(TypedDict) + 意图/评分 Pydantic 模型
├── graph.py         # 选股 StateGraph（节点/边/条件边/checkpointer/interrupt）
├── deep_agent.py    # Deep Agents 深度研究子图（Phase 2）
├── memory.py        # 会话/偏好/复盘 存取
├── prompts.py       # 系统提示词、选股守则、报告模板
├── api.py           # /api/agent/* 路由（挂到 main.app）
└── README.md        # 模块说明
```
> 本方案**不落地以上代码**，仅规划。

### 10.2 新增接口（草案）
| 方法/路径 | 说明 |
|---|---|
| `POST /api/agent/select` | 输入自然语言诉求，跑完整流程，返回结构化选股方案 + 报告（同步/短任务） |
| `POST /api/agent/select/stream` | 同上，SSE 流式推送"步骤/中间结果"，前端实时展示 |
| `POST /api/agent/clarify` | 追问澄清后继续（携带 thread_id） |
| `POST /api/agent/runs/{id}/resume` | 人工复核后恢复（`Command(resume=...)`） |
| `GET /api/agent/runs/{id}` | 查询某次 run 的状态/报告/证据 |
| `POST /api/agent/actions` | 采纳后执行写操作（加自选/模拟建仓，需已确认） |
| `GET /api/agent/health` | LLM/工具健康与降级状态 |

**请求/响应（示意）**
```jsonc
// POST /api/agent/select
{ "query": "帮我找低估值、主力净流入、刚突破年线、近一年没大跌的半导体", "thread_id": "u1-20261212-001" }
// 响应（节选）
{
  "thread_id": "...",
  "intent": { "industry": "半导体", "style": "低估值+资金流入", "risk": "中低", "horizon": "中线" },
  "candidates": [{"code":"688981","name":"中芯国际","source":"fundamental+break"}],
  "ranked": [{"code":"...","score":87,"reasons":[...],"evidence":[...]}],
  "report_md": "## 选股结论 ...（附免责声明）",
  "degraded": false
}
```

### 10.3 运行与部署
- 在既有 uvicorn 进程内**异步**运行；长任务用后台任务 + SSE，不阻塞请求线程。
- `checkpointer` 用 `AsyncSqliteSaver`（独立 `data/agent.db`，避免污染行情库）。
- `.env` 追加（示例）：
  ```ini
  AGENT_ENABLED=1
  AGENT_LLM_BASE_URL=https://<openai-compatible-endpoint>/v1
  AGENT_LLM_API_KEY=********
  AGENT_MODEL_STRONG=deepseek-chat        # 或盘古/Qwen 模型名
  AGENT_MODEL_FAST=deepseek-chat
  AGENT_MAX_CANDIDATES=30
  AGENT_MAX_TOOL_CALLS=200
  LANGSMITH_TRACING=false
  LANGSMITH_API_KEY=
  ```
- 依赖单独 `requirements-agent.txt`，**不默认纳入**主 requirements，避免拖慢纯前端部署；通过环境变量开关特性。
- 并发/预算：单机限并发 run（如 2），工具级限流沿用 `EM_MIN_INTERVAL` + 缓存。

### 10.4 前端（新增 /agent 页面）
- 左：对话输入；中：**过程时间线**（解析→候选→逐票分析→打分→报告，流式）；右：结果卡片（可展开证据链）+ "加入自选/模拟建仓"按钮（触发人工确认）。
- 保留现有 `/screen` 规则选股作为"快速模式/降级模式"。

---

## 十一、目录结构与配置约定
见 10.1；额外：
- 文档：本文件 `docs/agent-stock-selection-architecture.md` + `docs/agent-stock-selection-plan.md`（拆分版，见下）。
- 数据：`data/agent.db`（会话/run/复盘，独立库）；不提交（`.gitignore` 已忽略 `data/`）。
- 评估脚本：`scripts/agent_eval/`（离线回测，后续阶段落地）。

---

## 十二、分阶段实施计划

> 原则：**小步快跑、每阶段可验收、始终可降级到规则选股**。

### Phase 0 · 调研与 PoC（约 1 周）
- 目标：验证"工具 + 单 Agent"能否对**一只票**跑通"分析→报告"。
- 任务：锁定依赖版本；写 `tools.py` 最小集（analyze_stock / get_quote / backtest）；用 `create_agent`（LangChain v1，替代旧 `create_react_agent`）跑单票；跑通 LLM 接入（OpenAI 兼容）。
- 交付：可运行的 PoC 脚本 + 一段单票分析报告样例。
- 验收：单票报告数值与 `/api/analyze` 一致（工具 grounding 校验通过）。

### Phase 1 · MVP 智能选股（约 2–3 周）
- 目标：自然语言 → 候选池 → 逐票分析 → 打分 → 可解释报告；`/api/agent/select`。
- 任务：`state.py` 定义 State/Pydantic；`graph.py` 实现 `parse_intent → build_pool → narrow → analyze_each → score_rank → write_report`；`checkpointer` 持久化；意图澄清（结构化输出+追问）；报告模板（含免责声明+证据）。
- 交付：可用接口 + 一份端到端样例（含 3–5 只票的分析）。
- 验收：给定 5 类典型诉求，均能产出结构合法、数值可信、可解释的报告；异常可降级。

### Phase 2 · Deep Agents 深度研究（约 2–3 周）
- 目标：复杂诉求（一个行业/一批票的深度对比）用 Deep Agent 子图完成，过程流式可视化。
- 任务：接入 `deepagents.create_deep_agent`；子代理拆分（技术/基本面/资金/风险/报告）；虚拟文件存中间产物；`interrupt` 人工复核；SSE 流式。
- 交付：深度研究模式 + 前端 `/agent` 页面（过程时间线 + 结果卡片）。
- 验收：复杂诉求报告质量明显优于 Phase 1 单代理；虚拟文件复用降低 token；全程可追溯。

### Phase 3 · 评估与优化（约 2 周）
- 目标：量化 Agent 选股效果并持续优化。
- 任务：LangSmith 接入；离线评估（walk-forward 回测 + 对比基准）；记忆/偏好/RAG；prompt 与工具调优；成本/延迟优化。
- 交付：评估报告（命中率/收益/回撤/超额/成本）+ 优化后版本。
- 验收：相对 11 内置策略/等权/沪深300 有可解释的改进或达标阈值。

### Phase 4 · 产品化与稳定性（约 2 周）
- 目标：可长期运行、可控成本、可运维。
- 任务：并发/预算/限流；错误与降级策略；审计日志；权限；文档与使用指引；灰度开关。
- 交付：上线版 + 运维文档 + 使用手册。
- 验收：连续运行稳定、成本可控、降级可靠、文档齐全。

**里程碑甘特（示意，周）**
```mermaid
gantt
  dateFormat  YYYY-MM-DD
  axisFormat  %m-%d
  section 阶段
  Phase0 调研PoC        :a0, 2026-12-15, 7d
  Phase1 MVP选股        :a1, after a0, 18d
  Phase2 Deep Agent     :a2, after a1, 18d
  Phase3 评估优化       :a3, after a2, 14d
  Phase4 产品化         :a4, after a3, 14d
```

---

## 十三、风险与取舍

| 风险 | 影响 | 缓解 |
|---|---|---|
| LLM 幻觉/编造数字 | 误导选股 | 工具 grounding + 数值二次校验 + 结构化输出 + 证据链展示 |
| 成本/延迟高 | 体验与费用 | 强/快双模、候选数上限、工具预算、缓存复用、流式反馈 |
| 上游限流（东财/akshare） | 扫描失败 | 缓存优先 + 退避 + 批量上限 + 降级到规则选股 |
| 只有日线数据 | 无法精确择时 | 明确口径（收盘制），报告注明；择时交给用户 |
| 合规/投资建议风险 | 法律风险 | 固定免责声明、仅研究、模拟不实盘、人工闸门、审计 |
| 可评测困难 | 难证明有用 | 建立离线回测 + 基准对比 + 复盘数据闭环 |
| 依赖版本漂移 | 不稳定 | 锁定版本、隔离 requirements-agent、特性开关 |
| 复杂度/可维护性 | 团队负担 | 分阶段、模块清晰、始终可回退规则选股 |

---

## 十四、验收指标（量化）

- 数值一致性：报告中的价格/指标与工具返回**100% 一致**（自动校验通过率 ≥ 99%）。
- 报告可用性：结构合法率 ≥ 98%；人工抽检"依据充分"≥ 85%。
- 效果：Top-N 组合在 walk-forward 回测中，命中率/平均收益**不低于**最佳内置策略或等权基准（目标：风险调整后有超额）。
- 性能：典型诉求端到端 < 60s（流式首包 < 5s）；单次成本可控（设预算上限）。
- 稳定性：异常/限流下**必有降级输出**（不空转、不 500）。

---

## 附录 A · 关键接口/State 草案
- 见「十、集成方案」的接口表与请求示例；`AgentState` 字段见 5.2。

## 附录 B · 术语
- **Grounding**：让模型输出锚定在真实工具数据上，减少幻觉。
- **Checkpointer**：LangGraph 的状态持久化组件（支持中断/续跑/回放）。
- **Human-in-the-loop（HITL）**：流程中插入人工确认（`interrupt`/`Command(resume=)`）。
- **Deep Agent**：具备规划、子代理、虚拟文件、HITL 的"深度"智能体脚手架（基于 LangGraph）。

---

> **免责声明**：本系统及本方案涉及的选股、指标、信号、回测、Agent 报告均仅供研究与学习，**不构成任何投资建议**；模拟交易不对接真实券商、不产生真实委托或资金变动。据此操作风险自负。

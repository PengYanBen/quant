# Stage 1 · 功能规范手册

> 用途：描述当前系统每个功能 / 模块的**规格**（做什么、输入、输出、行为、约束），供开发、测试与 Agent 后续演进参考。
> 数据口径：A股日线；所有上游数据先落 SQLite 缓存（cache-first），抓取失败回退最近缓存并标注「缓存」。
> 免责声明：仅供研究，不构成投资建议。

## 0. 技术栈与运行架构

- **后端**：FastAPI + uvicorn + Jinja2；**分析**：pandas / numpy / TA-Lib；**缓存**：SQLite（`data/stock.db`）。
- **数据源**：东方财富直连（K线 `push2his` / 实时快照 `push2 clist`）+ AKShare（每日数据）。
- **请求流向**：`浏览器 → FastAPI → TraceMiddleware(日志) → 路由 → services(编排) → em_client/fetchers(抓取) → cache(SQLite) → indicators/signals/patterns/chip/strategies(计算)`。
- **运行**：`bash run.sh`（默认 8080，占用自动换端口）或 `python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8080`。
- **前端**：ECharts / flatpickr 本地托管，不依赖外网 CDN；PC / 平板 / 手机自适应。

## 1. 页面与模块规格

| 页面 | 路径 | 能力 | 主要接口 |
|---|---|---|---|
| 市场仪表盘 | `/` | 涨跌家数、涨跌停、涨幅榜、核心自选池 | `/api/market/overview`、`/api/universe` |
| K线技术分析 | `/kline` | K线 + MA/BOLL、成交量、可切换副图指标、买卖信号、61 形态、筹码分布 | `/api/analyze`、`/api/kline`、`/api/patterns`、`/api/chip` |
| 智能选股 | `/screen` | 基本面/行情筛选 + 技术策略扫描 + 信号扫描 | `/api/screen/fundamental`、`/api/screen/technical`、`/api/signal_scan` |
| 策略回测 | `/strategies` | 11 种策略一键回测（胜率/平均收益/最大盈亏/交易明细） | `/api/strategies`、`/api/backtest` |
| 每日数据 | `/data` | 龙虎榜/大宗/资金流/涨停/ETF/千股千评等（feed 注册表，可扩展） | `/api/feeds`、`/api/feed/{key}` |
| 模拟交易 | `/trade` | 模拟持仓记账本：买卖/盈亏/仓位/交易日志（不对接真实券商） | `/api/trade/*` |
| AI 选股 Agent | `/agent` | 自然语言选股、深度研究（需 `AGENT_ENABLED=1`） | `/api/agent/*` |

## 2. 技术指标（32 类）

纯 pandas/numpy 实现，公式对齐通达信/同花顺习惯：MACD、KDJ、BOLL、TRIX/TRMA、CR、SMA、RSI、VR/MAVR、ROC、DMI(+DI/-DI/DX/ADX/ADXR)、W&R、CCI、TR/ATR、DMA/AMA、OBV、SAR、PSY、BRAR、EMV、BIAS、TEMA、MFI、VWMA、PPO、WT、Supertrend、DPO、VHF、RVI、FI、ENE、STOCHRSI。

- **规范**：每个指标分组返回列式序列（与 K 线等长）。新增指标：在 `app/indicators.py` 加函数并加入 `compute_all()` 字典；前端副图下拉可选用。

## 3. K线形态（61 种，TA-Lib）

基于 TA-Lib 的 61 个 `CDL*` 函数，1:1 映射中文形态名（两只乌鸦/三只乌鸦/晨星/暮星/锤头/射击之星/吞噬/孕线/十字星…）。

- **输出**：`买入信号 / 未出现 / 卖出信号`（+100 / 0 / -100 归一）。
- **依赖**：需安装 `TA-Lib`（`requirements.txt` 已含 `TA-Lib>=0.6`）；未安装时形态识别优雅降级为空（不影响启动）。
- **接口**：`/api/analyze` 返回 `patterns`（今日命中）与 `pattern_all`（全部 61 种当日状态）。

## 4. 买卖信号研判

按指标阈值给出建议（KDJ/RSI/CCI/CR/WR/VR）：

- KDJ 超买(K>80 且 D>70 且 J>90)→卖出；超卖(K<20 且 D<30)→买入
- RSI6 ≥90 严重超买→卖出，≤10 严重超卖→买入（80/20 普通超买超卖）
- CCI >+100 超买→卖出，<-100 超卖→买入
- CR <40 建仓；W&R ≤20 见顶卖出、≥80 见底买入；VR 40–70 买进、160–450 获利了结

- **输出**：`recommendation`（买入/卖出/观望）、`buy_score`、`sell_score`、`net_score`、`signals[]`。

## 5. 筹码分布 CYQ

对最近 N 个交易日（默认 210 天，可调）按换手衰减计算各价位持仓占比。

- **输出**：获利比例、平均成本、90% 成本区间、70% 成本区间、集中度，及价格—占比分布（`levels[]` + `stats`）。
- **接口**：`/api/chip?code=&days=`。

## 6. 选股策略（11 种）+ 回测

放量上涨、均线多头、停机坪、回踩年线、突破平台、无大幅回撤、海龟交易法则、高而窄的旗形、放量跌停、低 ATR 成长、股票基本面选股（PE≤20 且>0、PB≤10、ROE≥15）。

- **扩展**：`app/strategies.py` 用 `@register` 注册 `Strategy` 子类，实现 `evaluate(df, funda)`；`/screen` 与 `/strategies` 自动出现并可回测。
- **回测**：`strategies.backtest(key, df, hold_days)` → 胜率 / 平均收益 / 最大盈亏 / 交易明细。

## 7. 每日数据（Feeds）

可扩展的 feed 注册表（`app/fetchers.py` 的 `@register_feed`）：分红配送、龙虎榜、大宗交易、行业/概念资金流、涨停、ETF、人气、千股千评、板块等。

- **接入**：`@register_feed("key", "名称", "分类", ttl=3600)` 定义返回 DataFrame 的函数，`/data` 页自动出标签，带缓存与容错。

## 8. 模拟交易

模拟持仓记账本（`app/trading.py`）：买入即进持股列表，实时按现价估算每票与总体盈亏、市值、仓位、可用资金；支持买入/卖出/编辑/删除/清空、初始资金设置、交易日志（可排序/筛选/分页）。

- **约束**：仅模拟，不对接真实券商，不产生真实委托与资金变动。

## 9. 智能选股 Agent

- **入口**：`/agent` 页面 + `/api/agent/*`（仅 `AGENT_ENABLED=1` 时挂载，默认不影响主系统）。
- **选股主链**：自然语言诉求 → 意图解析 → 候选池 → 多策略交叉缩小 → 逐票分析 → 打分 → 可解释报告。`POST /api/agent/select`（同步）/ `/select/stream`（SSE）。
- **深度研究**：Deep Agents（子代理 + 虚拟文件 + 综合报告）。`POST /api/agent/research`（同步）/ `/research/stream`（SSE）。
- **强约束**：LLM 只引用工具返回的真实数据、不得编造数字；写操作（加自选/建仓）经人工确认。
- **降级**：无 LLM 或缺 SDK 时输出数据版报告（`degraded=true`），不 500。
- **依赖**：单独 `requirements-agent.txt`（langchain / langgraph / deepagents 等）。

## 10. REST API 一览

`/api/market/overview`、`/api/universe`、`/api/search`、`/api/analyze`、`/api/kline`、`/api/signal`、`/api/patterns`、`/api/chip`、`/api/screen/fundamental`、`/api/screen/technical`、`/api/signal_scan`、`/api/strategies`、`/api/backtest`、`/api/feeds`、`/api/feed/{key}`、`/api/stock/{code}`、`/api/trade/*`、`/api/health`、`/api/agent/*`（需启用）。

## 11. 配置项（.env，模板见 `.env.example`）

| 键 | 说明 | 默认 |
|---|---|---|
| `LOG_LEVEL` / `MAX_LOG_TIME` / `LOG_DIR` | 日志级别 / 保留清理周期(秒) / 目录 | INFO / 3600 / app/logs |
| `EM_MIN_INTERVAL` / `EM_MAX_RETRY` / `EAST_MONEY_COOKIE` | 东财请求间隔 / 重试 / 可选 Cookie | 0.35 / 4 / 空 |
| `AGENT_ENABLED` | 是否挂载 Agent（`/agent`、`/api/agent/*`） | 0 |
| `AGENT_LLM_BASE_URL` / `AGENT_LLM_API_KEY` / `AGENT_MODEL_STRONG` | OpenAI 兼容端点 / key / 模型 | 空 / 空 / deepseek-chat |
| `AGENT_MAX_CANDIDATES` / `AGENT_MAX_TOOL_CALLS` | 候选池 / 工具调用预算 | 30 / 200 |

> `.env` 已在 `.gitignore` 中，不入库。

## 12. 免责声明

本系统所有指标、信号、策略、回测、Agent 报告均仅供学习研究，**不构成任何投资建议**；模拟交易不对接真实券商。据此操作风险自负。

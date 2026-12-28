# InStock · A股智能分析系统

一个面向 A 股（沪深京）的 **Web 股票分析系统**，参考 [myhhub/stock](https://github.com/myhhub/stock) 的功能设计，数据基于 [akshare](https://github.com/akfamily/akshare) 与东方财富，技术指标/筹码/选股回测用 pandas + numpy（形态识别用 TA-Lib）。界面参考通达信/同花顺的操作习惯，PC / 平板 / 手机自适应。

> 仅供学习与研究，不构成投资建议。股市有风险，投资需谨慎。

---

## 一、快速开始

```bash
cd quant
pip install -r requirements.txt

# 可选：按需配置（日志级别/日志保留时长/东财请求节流等），不配置则用默认值
cp .env.example .env

bash run.sh            # 默认 http://127.0.0.1:8080（仅本机；端口占用会自动换端口）
# 或（统一受控入口，内置监听地址安全校验）：python3 -m app.server --host 127.0.0.1 --port 8080
```

浏览器打开 `http://<主机>:8080/` 即可。首次打开某个页面时，系统按需抓取并缓存数据，之后秒开。

> 图表库 ECharts 已**本地托管**（`web/static/js/echarts.min.js`），不依赖任何外网 CDN，内网 / 受限网络下 K 线页也能正常出图。
>
> 数据依赖东方财富接口。若短时间访问过频会被临时限流，系统会自动回退到本地缓存并标注「缓存」。可在 `.env` 配置 `EAST_MONEY_COOKIE` 提升稳定性，或调大 `EM_MIN_INTERVAL`（默认 0.35s）。

---

## 二、功能一览

| 模块 | 说明 | 页面 |
|---|---|---|
| 市场仪表盘 | 涨跌家数、涨跌停、涨幅榜、核心自选池 | `/` |
| K线技术分析 | K线+MA/BOLL、成交量、可切换副图指标、买卖信号、K线形态、筹码分布 | `/kline` |
| 智能选股 | 基本面/行情筛选 + 技术策略扫描 + 买卖信号扫描 | `/screen` |
| 策略回测 | 11 种选股策略一键回测（胜率/平均收益/最大盈亏/交易明细） | `/strategies` |
| 每日数据 | 分红配送、龙虎榜、大宗交易、行业/概念资金流、涨停、ETF、人气、千股千评、板块等 | `/data` |
| 模拟交易 | 模拟持仓记账本：买入/卖出、持股列表、每票与总体盈亏、仓位与可用资金（可编辑/删除，含交易日志；仅模拟，不对接真实券商） | `/trade` |
| 次日价格预测 | T+1 次日最高/最低/收盘价概率预测：Monte Carlo / ARIMA / GARCH / HMM / LightGBM / XGBoost / 融合；分位区间 + 涨跌横概率 + 样本外对比回测（需 `PREDICTION_ENABLED=1`，默认关闭） | `/prediction` |

### 技术指标（32 类，纯 pandas/numpy 实现，公式对齐通达信/同花顺习惯）
MACD、KDJ、BOLL、TRIX/TRMA、CR、SMA、RSI、VR/MAVR、ROC、DMI(+DI/-DI/DX/ADX/ADXR)、W&R、CCI、TR/ATR、DMA/AMA、OBV、SAR、PSY、BRAR、EMV、BIAS、TEMA、MFI、VWMA、PPO、WT、Supertrend、DPO、VHF、RVI、FI、ENE、STOCHRSI。

### K线形态（61 种）
基于 TA-Lib 的 61 个 `CDL*` 函数，一一对应「两只乌鸦、三只乌鸦、晨星、暮星、锤头、射击之星、吞噬、孕线、十字星……」等 61 个中文形态，输出 `买入信号 / 未出现 / 卖出信号`。

### 买卖研判
按指标阈值给出建议（KDJ/RSI/CCI/CR/WR/VR）：
- KDJ 超买(K>80 且 D>70 且 J>90)→卖出；超卖(K<20 且 D<30)→买入
- RSI6 ≥90 严重超买→卖出，≤10 严重超卖→买入（80/20 为普通超买超卖）
- CCI >+100 超买→卖出，<-100 超卖→买入
- CR <40 建仓；W&R ≤20 见顶卖出、≥80 见底买入；VR 40–70 买进、160–450 获利了结

### 筹码分布 (CYQ)
对最近 N 个交易日（默认 210 天，可调）按换手衰减计算各价位持仓占比，输出：获利比例、平均成本、90% 成本区间、70% 成本区间、集中度，并绘制价格—占比分布图。

### 选股策略（11 种）+ 模板
放量上涨、均线多头、停机坪、回踩年线、突破平台、无大幅回撤、海龟交易法则、高而窄的旗形、放量跌停、低 ATR 成长、股票基本面选股（PE≤20 且>0、PB≤10、ROE≥15）。

---

## 三、项目结构

```
quant/
├── app/
│   ├── config.py          # 配置：路径、限流间隔、缓存 TTL、日志配置（读取根目录 .env）
│   ├── logging_setup.py   # 【错误日志追踪】请求失败 / 后端异常记录 + 定时清理
│   ├── cache.py           # SQLite 缓存层（DataFrame 存表 + TTL 元数据）
│   ├── em_client.py       # 东方财富直连客户端（K线/实时快照，限流+重试+backoff）
│   ├── indicators.py      # 32 个技术指标（pandas/numpy）
│   ├── patterns.py        # 61 个 K 线形态（TA-Lib CDL*）
│   ├── signals.py         # 买卖信号规则
│   ├── chip.py            # 筹码分布 CYQ
│   ├── strategies.py      # 11 个选股策略 + 回测引擎 + 策略模板
│   ├── fetchers.py        # 每日数据源注册表（可扩展）
│   ├── services.py        # 编排层：抓取/缓存/分析/选股
│   ├── trading.py         # 模拟交易：持仓记账 + 买卖/编辑/删除 + 盈亏/仓位汇总
│   ├── main.py            # FastAPI 应用：页面 + REST API（接入日志中间件 / 异常处理 / lifespan）
│   ├── prediction/        # 【Stage2·可选】T+1 次日价格预测模块（独立、默认关闭；详见 docs/stage2/）
│   └── logs/              # 错误日志目录（app.log 运行时生成；除 .gitkeep 外均被 .gitignore 忽略）
├── web/
│   ├── templates/         # Jinja2 页面（base/index/kline/screen/strategies/data/trade）
│   └── static/            # app.css / app.js / echarts.min.js（ECharts 本地托管）
├── data/                  # SQLite（stock.db 自动创建；.gitignore 忽略）
├── seed_data.py           # 预热度脚本：批量缓存自选池 K 线
├── .env                   # 本地配置（不入库，.gitignore 忽略）
├── .env.example           # 配置模板（入库）
├── requirements.txt
├── requirements-prediction.txt   # 【Stage2·可选】预测模块依赖（默认不装）
└── run.sh
```

### 运行机制（请求流向）
```
浏览器 → FastAPI(uvicorn)
        → TraceMiddleware(日志/异常捕获, logging_setup.py)
        → 路由(main.py) → services(编排) → em_client / fetchers(抓取) → cache(SQLite)
                                        → indicators / signals / patterns / chip / strategies(计算)
```
所有上游数据先落 SQLite 缓存，UI 优先读缓存；抓取失败自动回退最近缓存，保证页面稳定。

### REST API 速览
`/api/analyze`（K线+指标+信号+形态+筹码）、`/api/kline`、`/api/signal`、`/api/chip`、`/api/patterns`、
`/api/market/overview`、`/api/screen/fundamental`、`/api/screen/technical`、`/api/signal_scan`、
`/api/backtest`、`/api/feed/{key}`、`/api/search`、`/api/trade/*`、`/api/health`。
`/api/prediction/*`（T+1 预测，需 `PREDICTION_ENABLED=1`）：`health`、`models`、`run`、`results`、`result/{id}`、`history`、`metrics`、`backtest/run`、`backtest/results`、`actuals`。

---

## 四、扩展指南

**新增一个「每日数据」抓取方法**（例如你关注的某类数据）：
```python
# app/fetchers.py 末尾追加
@register_feed("my_feed", "我的关注数据", "basic", ttl=3600)
def fetch_my_feed(**kw):
    import akshare as ak
    return ak.某接口(...)      # 返回 DataFrame 即可
```
刷新 `/data` 页面即出现新标签，自动带缓存与容错。

**新增一个选股策略**：
```python
# app/strategies.py 末尾追加
@register
class MyStrategy(Strategy):
    key, name, desc = "my_strategy", "我的策略", "一句话说明"
    def evaluate(self, df, funda=None):
        # df: 含 open/high/low/close/volume/amount/pct_chg/turnover 的 DataFrame
        ok = ...            # 返回是否命中
        return self._match(ok, "命中说明")
```
`/screen` 与 `/strategies` 页面自动出现该策略，可直接回测。

**新增指标**：在 `indicators.py` 加函数并加入 `compute_all()` 字典即可；前端副图下拉可选用。

**主动记录后端错误**（任意模块）：
```python
from app.logging_setup import log_error, get_logger
try:
    ...
except Exception as e:
    log_error("抓取 K 线失败 code=%s" % code, exc=e)   # 写入 app/logs/app.log
```

---

## 五、日志与错误追踪

系统内置错误日志追踪模块 `app/logging_setup.py`，用于排查线上问题：

- **记录什么**
  - **请求失败**：任何返回状态码 ≥ 400 的请求（方法、路径、query、耗时、来源 IP）；
  - **后端执行错误**：请求处理中未捕获的异常（记录完整 traceback，并向前端返回干净的 JSON `500`）；
  - **主线程 / 后台线程**的未捕获异常（通过 `sys.excepthook` / `threading.excepthook` 兜底）。
- **记录到哪**：`app/logs/app.log`，按小时自动轮转。示例：
  ```
  2026-12-12 10:53:02 [WARNING] REQUEST FAILED GET /api/does-not-exist -> 404 (0.4ms) client=127.0.0.1
  2026-12-12 10:53:02 [ERROR] UNHANDLED EXCEPTION during request: POST /api/trade/order client=127.0.0.1
  Traceback (most recent call last): ...
  ```
- **自动清理**：后台守护线程按 `MAX_LOG_TIME` 周期删除过期日志文件（当前正在写的 `app.log` 不会被删除）。

相关配置见根目录 `.env`（模板为 `.env.example`）：

```ini
# 日志保留 / 清理周期（秒）：3600 = 每 1 小时清理一次，超过该时长的日志文件会被删除
MAX_LOG_TIME=3600
# 日志级别：DEBUG / INFO / WARNING / ERROR
LOG_LEVEL=INFO
# 日志目录（相对项目根目录或绝对路径；默认 app/logs）
# LOG_DIR=app/logs
```

> `.env` 含本地配置，已在 `.gitignore` 中忽略，不会入库；请用 `cp .env.example .env` 生成自己的配置。

---

## 六、数据与稳定性说明

- 所有数据先落 SQLite 缓存，UI 优先读缓存，抓取失败自动回退到最近一次缓存（标注「缓存」）。
- 东方财富对高频请求有限流；系统内置请求间隔 `EM_MIN_INTERVAL`、重试指数退避、可选 Cookie。
- 分红/龙虎榜/大宗交易/财务/人气等来自 akshare 的封装接口；K线与实时快照走东方财富直连（更稳）。
- 图表库 ECharts 采用本地托管，避免外网 CDN 不可达时 K 线页卡死。
- 首次预热度：可运行 `python3 seed_data.py`，把自选池 K 线批量缓存，之后选股/回测秒开。

## 七、更新日志

- **2026-12-14（Stage2 质量加固）**：依据代码审查修复 P1 问题——数据硬校验(拒绝坏 OHLC/非正价/NaN/Inf/负量额)、来源·复权·新鲜度元数据(em_client→cache→services→适配器)、按交易日涨跌停规则统一约束所有模型、Monte Carlo 概率与受约束样本同源、ML 分位单调性检查、Walk-Forward 失败透明化(有效日/覆盖率/incomplete)、区间文案改“名义 P10–P90”、对比裁定改预指定参照(规避选择偏差)、actuals 持久化、API 参数校验、受限任务线程池、自检拆核心/可选+回归用例。
- **2026-12-14（Stage2）**：新增独立的「T+1 次日价格预测」模块（`app/prediction/`，默认关闭 `PREDICTION_ENABLED=0`）：Monte Carlo / ARIMA / GARCH / EGARCH / HMM + LightGBM / XGBoost 分位 + 静态融合；分位区间、涨跌横概率、样本外对比回测、actuals 回填、`/prediction` 页面（ECharts 图表化）；真实数据对比报告（8 票×15 日，融合尚未证明更优→保留独立模型）。设计/进度/使用/报告见 `docs/stage2/`。

- **2026-12-12**：模拟交易再增强——「成交时间」改为可点选的日期时间选择控件（flatpickr，本地托管、支持手动输入），改动即自动带当日收盘价；单只股票 / 全部交易日志支持**按时间升降序排序**与**起止日期范围筛选**，并支持分页/逐条删除/清空。
- **2026-12-12**：模拟交易增强——买入/卖出支持「成交时间」（默认当前时间、精确到秒；改动时间自动带出当日收盘价作参考、仍可手动改价）；「名称」留空自动按代码带出；持股列表代码可点击跳转 K 线；交易日志支持按股票查看/分页/单条删除/按股票或全部清空，避免日志无限累积。
- **2026-12-12**：重构「模拟交易」为**模拟持仓/记账本**——买入即进入持股列表，实时按现价估算每票与总体盈亏、市值、仓位、可用资金；支持买入/卖出/编辑/删除/清空与初始资金设置（新增 `positions` 表、`trade_log.realized_pnl`，新增 `/api/trade/positions`、`/summary`、`/position/edit`、`/position/{code}`(DELETE)、`/settings`、`/clear` 接口）。
- **2026-12-12**：修复「每日数据」feed 接口在数据含 `NaN`/`Infinity` 时返回 500 的重大问题（新增 `SafeJSONResponse` 全站兜底 + `fetchers` 记录序列化修正）；`/api/trade/order` 非法 JSON 改为返回 400。
- **2026-12-12**：新增错误日志追踪模块（`app/logging_setup.py` + `app/logs/`），记录请求失败与后端异常，支持按 `MAX_LOG_TIME` 定时清理；新增根目录 `.env` / `.env.example` 配置。
- **2026-12-12**：K 线图表库 ECharts 改为本地托管（`web/static/js/echarts.min.js`），修复受限网络下 K 线页卡死；K 线页图表库加载失败时给出降级提示。

## 八、T+1 次日价格预测模块（Stage2，可选，默认关闭）

在现有行情/指标基础上，独立新增的「次日价格概率预测」模块（代码在 `app/prediction/`，**默认关闭、不影响主系统**）。预测每只股票下一交易日的**最高价 / 最低价 / 收盘价**，输出分位区间与上涨/下跌/横盘概率，并支持**样本外对比回测**。

**模型竞技场**
- 统计基准：`Monte Carlo`（经验 OHLC 联合分布）、`ATR`、`naive`（自包含，仅需主依赖）。
- 统计进阶：`ARIMA`（收益）、`GARCH`/`EGARCH`（条件波动）、`HMM`（市场状态）。
- 机器学习：`LightGBM`/`XGBoost` 分位回归（P10/25/50/75/90）。
- 融合：静态加权。**融合是否更优由样本外回测数据裁定，不预设更优**（当前真实数据小样本对比显示融合尚未证明更优 → 保留独立模型）。

**启用**
```bash
.venv/bin/pip install -r requirements-prediction.txt   # 统计基准无需；ARIMA/GARCH/HMM/LightGBM/XGBoost 需
# .env 设 PREDICTION_ENABLED=1 后重启；访问 /prediction，接口 /api/prediction/*
```

**前端 `/prediction`**：模型竞技场表 + ECharts 预测区间图 + 对比回测 verdict + 各模型 MAE 图 + actuals 真实值对照。

**独立库/目录**：`data/prediction.db`、`data/prediction_models/`（均 `.gitignore`）。

**主要接口**：`/api/prediction/` `health`、`models`、`run`、`results`、`result/{id}`、`history`、`metrics`、`backtest/run`（`mode=compare` 多模型样本外对比）、`backtest/results`、`actuals`。

**文档**：设计与迭代进度 [`docs/stage2/stage2.md`](./docs/stage2/stage2.md) · 使用说明 [`docs/stage2/usage.md`](./docs/stage2/usage.md) · 真实数据对比报告 [`docs/stage2/comparison-report.md`](./docs/stage2/comparison-report.md)。

> 状态（诚实）：统计基准 + ML 分位 + 融合已可运行；样本外对比显示融合尚未证明优于最佳独立模型；更长窗口/更多样本、训练池/预测池分离、Brier/校准等为后续。默认关闭，不影响主系统。

---

## 九、免责声明

本系统仅用于学习与研究，所有指标、信号、策略、回测结果仅供参考，**不构成任何投资建议**。模拟交易模块不对接真实券商、不产生真实委托与资金变动。据此操作风险自负。

## 十、多周期 · 历史时点预测（Multi-Horizon PIT）

在既有 T+1 预测基础上新增**六周期（T+1/T+2/T+3/T+5/T+10/T+20）**预测，支持**历史日期回看**与**严格历史时点（Point-in-Time）模拟**两种模式、预测自动兑现与分周期评估。

- API：`GET /api/prediction/horizons`、`GET /api/prediction/available-dates`、`POST /api/prediction/multi-horizon`、`POST /api/prediction/settle`、`GET /api/prediction/outcomes`、`GET /api/prediction/evaluation/multi-horizon`。
- 模式 A「当前模型回看」= 非严格历史回测；模式 B「严格历史模拟」= 仅用基准日之前已成熟样本（价格类）。
- 文档：`docs/multi_horizon_pre_implementation_audit.md`、`docs/MULTI_HORIZON_ARCHITECTURE.md`、`docs/HISTORICAL_PREDICTION_MODES.md`、`docs/POINT_IN_TIME_DATA_POLICY.md`、`docs/MULTI_HORIZON_API.md`、`docs/MULTI_HORIZON_TEST_REPORT.md`、`docs/MULTI_HORIZON_MIGRATION.md`、`docs/MULTI_HORIZON_IMPLEMENTATION_REPORT.md`。
- 启用：`.env` 设 `PREDICTION_ENABLED=1` 后重启，访问 `/prediction` 页「多周期预测」卡片。

### 历史 OOS 回测与本地 CSV 预测（2026-12-28）

新增独立的研究型 walk-forward 回放：`statistical_mc / naive / LightGBM` 按时间生成样本，MAE 风险分位只使用当时已成熟且同制品的历史标签，并复用正式买入约束、T+1 次日开盘成交、成本和共用现金组合模拟。它**不写入生产预测事件或 Forward OOS**，也不会自动更新模型。

完整参数、输出字段、网页逐笔交易说明和本次结果解读见 **[历史 OOS 回测与历史数据预测指南](docs/historical_oos/README.md)**。UI 数据来源、缺失字段、术语和截图见 **[预测决策工作台 UI 审查与改造记录](docs/ui/DECISION_UX_AUDIT.md)**。

普通用户启动后访问 `/prediction`，默认进入“普通用户模式”：依次选择股票、基准日、T+1/T+2/T+3 和资金，即可查看后端给出的决策状态、最高可接受买价、股数、止盈止损、退出日、情景收益、费用和 Walk-forward 模拟交易。买入下限、TP2 或卖出比例未验证时会明确显示 BLOCKED / INSUFFICIENT_EVIDENCE；切换“专业分析模式”可查看完整 OOS/PIT、模型制品、trace 和评估诊断。

最快开始：

```powershell
# 回测：只跑 MC + naive，结果写入 docs/historical_oos/600000_summary.json
.\.venv\Scripts\python.exe scripts\run_historical_oos_replay.py `
  --codes 600000 --warmup-prediction-start 2024-10-01 `
  --evaluation-start 2025-01-01 --horizons 1 2 3 --skip-lgbm `
  --docs-output docs\historical_oos\600000_summary.json

# 用导出的 qfq.csv 做截至 2026-12-24 的 T+1 离线预测（自动截断未来行）
.\.venv\Scripts\python.exe scripts\predict_from_history.py `
  --csv data\research\historical_oos\hist_oos_20261227T125748Z\600000\qfq.csv `
  --code 600000 --as-of 2026-12-24 --horizon 1
```

若要在网页/API 中模拟历史某日的多周期预测，使用 `POST /api/prediction/multi-horizon` 并传 `base_date` + `prediction_mode=strict_point_in_time`；不传 `base_date` 则预测最新行情。`current_model_replay` 可能包含基准日之后的信息，不能当作严格回测。当前 qfq 数据缺少历史数据版本快照，因此即便是 strict 模式也属于价格类历史时点模拟，而非完整 Archived Strict PIT。

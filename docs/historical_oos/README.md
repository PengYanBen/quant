# 历史 Walk-forward 回测、字段诊断与历史数据预测指南

更新日期：2026-12-28。本文对应 `scripts/run_historical_oos_replay.py` 与离线预测工具 `scripts/predict_from_history.py`。

> 所有结果只用于研究和学习，不构成投资建议。历史回放、模拟成交和预测区间都不能保证未来收益；本工具不会连接券商或产生真实委托。

## 1. 先区分三个入口

| 需求 | 推荐入口 | 结果性质 |
|---|---|---|
| 用一段历史行情做 walk-forward、评估概率区间、MAE 风险分位、买入约束和组合成本 | 本文的 `run_historical_oos_replay.py` | 研究型 `HISTORICAL_REPLAY_OOS`，不写入生产 OOS 证据 |
| 在网页上对某只股票做普通 T+1 模型对比回测 | `POST /api/prediction/backtest/run` 或 `/prediction` 页面 | 原有 Stage2 回测，不等同于本文的“决策 + 共用现金组合”回放 |
| 模拟系统在历史某一天会给出什么多周期预测 | `POST /api/prediction/multi-horizon`，`prediction_mode=strict_point_in_time` | 价格类数据的历史时点模拟；当前 qfq 历史不是存档的原始数据版本，因此仍不是完整 Archived Strict PIT |
| 用最新行情预测下一交易日或 T+N | `/prediction` 页面、`/api/prediction/run` 或 `/api/prediction/multi-horizon` | 生产预测流程；是否可用于正式决策取决于模型、校准和 OOS 证据状态 |
| 直接读取回测导出的 `qfq.csv`，在指定历史截断日重新预测 | `predict_from_history.py` | 离线统计 MC 研究预测，不写数据库、不更新生产模型 |

特别注意：`current_model_replay`（“当前模型回看”）可能使用基准日之后的数据估计分布，**不能当作严格历史回测**。历史评估应使用 `strict_point_in_time` 或本文的因果 walk-forward 回放。

如果只是想在网页上看懂某只股票的买卖条件和历史交易，优先打开 `/prediction` 的**普通用户模式**：统一选择股票、基准日、T+1/T+2/T+3 和资金，再查看决策卡、费用、情景与 Walk-forward 逐笔记录。操作细节见第 7.2 节。

## 2. 安装与准备

在项目根目录执行（Windows PowerShell）：

```powershell
cd D:\coding\quant
.\.venv\Scripts\python.exe -m pip install -r requirements-baostock.txt
```

如果需要回放中的 LightGBM，再安装：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-prediction.txt
```

只运行 `naive + statistical_mc` 时可加 `--skip-lgbm`，无需 LightGBM。数据源为 Baostock 前复权日线；运行时需要能访问其数据服务。

## 3. 快速跑一只股票

下面的命令使用 2020 年以来的行情，2024-10-01 起生成风险样本，2025-01-01 起进入正式评估，预测 T+1/T+2/T+3，并跳过 LightGBM：

```powershell
.\.venv\Scripts\python.exe scripts\run_historical_oos_replay.py `
  --codes 600000 `
  --data-start 2020-01-01 `
  --warmup-prediction-start 2024-10-01 `
  --evaluation-start 2025-01-01 `
  --horizons 1 2 3 `
  --mc-sims 200 `
  --skip-lgbm `
  --workers 4 `
  --docs-output docs\historical_oos\600000_summary.json
```

完整模型版本（MC、naive、LightGBM）可运行：

```powershell
.\.venv\Scripts\python.exe scripts\run_historical_oos_replay.py `
  --codes 600000 600036 `
  --data-start 2020-01-01 `
  --warmup-prediction-start 2024-10-01 `
  --evaluation-start 2025-01-01 `
  --horizons 1 2 3 `
  --mc-sims 200 `
  --lgbm-estimators 60 `
  --refit-interval 60 `
  --capital 100000 `
  --workers 4 `
  --docs-output docs\historical_oos\summary.json
```

参数含义：

- `--data-start`：特征、训练和行情预热的起点。
- `--warmup-prediction-start`：开始生成“评估期之前”的预测样本，为因果 MAE 风险分位积累历史；这些样本不计入正式评估收益。
- `--evaluation-start`：正式 OOS 预测与决策评估起点。每个基准日只能使用当时已经成熟的标签。
- `--end`：行情请求截止日；默认是运行当天（北京时间）。需要复现某次实验时请显式固定，例如 `--end 2026-12-27`。
- `--horizons`：研究回放的交易日周期，默认 `1 2 3`。
- `--capital`：每个股票组合共用的初始现金；同一组合最多持有一个仓位，不是每个信号都独立满仓。
- `--docs-output`：把本次多股票汇总 JSON 写到指定位置；不会自动生成 Markdown。

重复调试且确认数据、模型和周期一致时，可以加：

```powershell
--use-sample-cache --use-decision-cache
```

样本缓存按股票、数据起止、MC/LightGBM 参数和周期命名；决策缓存还包含评估起点、资金、风险参数、MAE 计算版本、日期契约和诊断版本。**更换数据区间、模型参数或评估窗口后，不要复用不匹配的旧缓存。**

本轮样本日期契约版本为 `hist_sample_date_contract_v2`。使用 `--use-sample-cache` 时，如果旧缓存缺少 `prediction_target_date`、`entry_date_planned`、`earliest_exit_date` 或 `holding_horizon` 等字段，脚本会自动重新 enrich，而不是继续复用错误的 `None` 日期。决策缓存 key 也包含日期契约与 `hist_decision_diagnostics_v3`，旧决策会自动重算诊断投影。若修改了特征、模型、风险或成交算法，仍应显式使用新的数据目录或禁用缓存。

## 4. 输出文件怎么看

默认输出根目录是 `data/research/historical_oos/`：

```text
data/research/historical_oos/
├── latest_summary.json
├── sample_cache/
└── hist_oos_<UTC时间>/
    ├── summary.json
    └── 600000/
        ├── report.json      # 紧凑指标、完整性、泄漏检查、策略汇总
        ├── details.json     # 逐日决策、交易和组合曲线，文件可能很大
        └── qfq.csv          # 本次实际使用的前复权 OHLCV 数据
```

`--docs-output` 写出的是本次运行的多股票汇总副本。`data/` 通常不入库；`docs/historical_oos/` 中的 JSON 是便于查看的报告副本。

### 4.1 数据与泄漏检查

先检查 `reports[i]`：

- `data.calendar_and_integrity`：交易日缺失、OHLC 异常、重复日期等。缺失日期可能是停牌或供应商缺行，系统不会前向填充。
- `leakage_checks.passed`：必须为 `true`；同时查看 `future_mae_label_leak_count`、`lightgbm_training_cutoff_after_prediction_count` 和 `prediction_cutoff_mismatch_count`。
- `windows`：评估预测起止日、标签成熟区间、风险预热样本数。
- `isolation`：应为 `HISTORICAL_REPLAY_OOS`，且 `writes_prediction_events=false`、`forward_oos_eligible=false`。

### 4.2 预测准确率

`accuracy` 的键形如 `statistical_mc|T+1`、`lightgbm|T+3`。重点字段：

- `close.mae` / `close.rmse` / `close.nmae`：终点收盘价误差；跨股价比较优先看归一化后的 `nmae`。
- `high` / `low`：终点最高价、最低价误差。
- `direction_accuracy`：方向准确率，需要结合涨跌阈值和样本分布解读。
- `coverage80` / `coverage50`：P10–P90、P25–P75 区间实际覆盖率；名义 80% 区间的理想覆盖率应接近 0.8，但还要看宽度。
- `avg_width80`：80% 区间平均宽度。
- `target_intervals.high/low/close`：三个目标分别的覆盖率、宽度和 pinball loss。
- `path`：持有期实际/预测 MAE、MFE 对比。

模型比较使用 `accuracy_date_alignment` 中各周期的**共同预测日期**，避免某个模型多出几天造成不公平比较。

### 4.3 MAE 风险分位与决策

`risk_quantile_groups` 按模型、周期和制品汇总 mean/p50/p75/p90/p95。只有同一股票、模型、周期、特征/校准/制品和计算版本一致，且至少有 20 个历史 MAE 样本时，分位才被认为可靠；否则使用分位的决策会 fail-closed，不会偷偷退回平均 MAE。

`mae_quantile_sensitivity` 展示 MAE 分位是否真正改变了买入上限和止损。`RESEARCH_RISK_PARAMS` 是本轮研究固定参数，不代表适合你的风险偏好。

### 4.4 组合与成交

`strategies` 的键形如：

```text
statistical_mc|T+1|p75
lightgbm|T+3|p90
naive|T+2|mean
```

每个策略重点看：

- `decision_count` / `approved_decision_count`：决策数和通过风险约束的数量。
- `entry_order_count` / `n_trades` / `n_entries`：实际委托、成交和交易数量。
- `entry_skip_reasons`、`fill_rate_of_approved_decisions`：为什么没有成交。
- `cumulative_return`、`max_drawdown_pct`、`win_rate`、`profit_factor`。
- `costs_closed_trades`：佣金、印花税、过户费和滑点。
- `exit_reason_counts`：止损、止盈、时间退出等原因。

报告还包含两个面向网页的只读投影：

- `trade_details.<model|T+n|risk>`：把已有 orders、trades、期末持仓和成本配置关联成逐笔记录。字段包括预测日、模型/版本、周期、qfq/raw 预测买价、实际买卖日期/价格/股数、费用分项、净盈亏、净收益率、状态和退出原因。缺失值保持 `null`；旧记录没有入场股数时会用退出股数回退，并标记 `legacy_fallback_equal_to_exit_shares`。
- `validation_series.<model|T+n>`：已有预测收盘分位与 `label_date` 对应 qfq 实际收盘的逐点对照，仅供图表使用。MAE、RMSE、覆盖率仍直接读取 `accuracy` 汇总，前端不会根据这些点另算一套指标。

如果 `n_trades=0`，`cumulative_return=0` 和 `max_drawdown_pct=0` 只表示**全程空仓**，不表示策略稳健或已经验证有效；此时 `win_rate=null`、`profit_factor=null`。日线无法判断盘中触发顺序，因此“高开后盘中触及买价”不会被假设为成交。

网页交易明细优先读取 `trading_performance_status` 与 `performance_evaluable`：`NO_FILLED_TRADES` 表示无成交、收益无法评价；`NO_CLOSED_TRADES` 表示有持仓但没有已平仓交易，已实现收益和胜率无法评价；只有 `EVALUATED` 才展示 `evaluated_net_pnl`、`evaluated_max_drawdown` 等交易绩效。无成交时这些评价字段为 `null`，不会显示成“0 元盈利、0% 胜率”。

PowerShell 快速查看汇总：

```powershell
$r = Get-Content docs\historical_oos\summary.json -Raw -Encoding UTF8 | ConvertFrom-Json
$r.reports | ForEach-Object { [PSCustomObject]@{ Code=$_.code; LeakCheck=$_.leakage_checks.passed; Samples=$_.sample_counts.evaluation_valid_predictions } }
$r.reports[0].accuracy.'statistical_mc|T+1'.close
$r.reports[0].strategies.'statistical_mc|T+1|p75'
```

## 5. 本次已有结果怎么读

当前 `docs/historical_oos/summary.json` 是**两次真实运行的明确分账户档案**，顶层 `source_runs` 和每只股票的 `source_run_id` 记录来源。两只股票的价格口径、运行版本和策略账本不同，禁止合并计算胜率、净收益、成交率或最大回撤。

| 股票 | 来源运行 | 交易价格/公司行为口径 | 成交情况 |
|---|---|---|---|
| 600000 | `hist_oos_20261228T091157Z` | raw 未复权 OHLC + 公司行为；qfq 用于预测和准确率；已修复旧样本日期缓存 | 45 个独立策略组合中，14 个各 1 笔入场，共 14 笔已平仓、0 笔期末持仓；其余 31 个无入场 |
| 600036 | `hist_oos_20261227T125748Z` | **旧版 qfq 组合执行回退**，保留真实模拟成交用于透明展示，不能称为 raw/公司行为已验证 | 45 个独立策略组合合计 24 笔已平仓记录；不是同一账户的 24 笔交易 |

600000 的 14 笔策略范围内交易中，1 个策略盈利、13 个亏损。它们分属不同模型/周期/风险分位的独立账户，不能把净盈亏相加后当成一个账户的累计收益。预测准确率与策略盈利能力必须分开看。

### 5.1 600000 旧 0 批准的真正原因

修复前运行 `hist_oos_20261228T051214Z` 有 21,545 条决策、4,309 个样本。首道终止门为：

| 首道原因 | 数量 | 说明 |
|---|---:|---|
| `EXIT_DISTRIBUTION_MISMATCH` | 12,645 | 旧缓存 `prediction_target_date=None`，导致 T+2/T+3 无法核对退出目标日 |
| `BLOCKED_HORIZON_T1` | 6,390 | T+1 入场后不能当日卖出，正确阻断 |
| `MAE_SAMPLE_INSUFFICIENT` | 1,824 | 风险样本不足 |
| `MAE_EVIDENCE_MISSING` | 502 | 无可用风险证据 |
| `MAE_VERSION_INCONSISTENT` | 184 | MAE 计算版本不一致 |
| 批准 | **0** | 主要是旧日期缓存造成的 12,645 条误阻断 |

修复后，同样 21,545 条决策中 **12,645 条批准进入模拟**；日期不匹配降为 0，T+1 的 6,390 条和 MAE 的 2,510 条阻断保持不变。风险阈值、买卖公式和成交条件没有放宽。完整 15 字段诊断表、按模型/周期/风险分位计数及复现命令见：

- [核心字段诊断表](DECISION_FIELD_DIAGNOSTICS.md)
- [修复前阻断计数](diagnostics/600000_before_blockers.json)
- [修复后阻断计数](diagnostics/600000_after_blockers.json)
- [入场/退出 Holdout 验证](diagnostics/600000_rule_validation.json)

重新生成阻断统计：

```powershell
.\.venv\Scripts\python.exe scripts\summarize_decision_blockers.py `
  --details data\research\historical_oos\hist_oos_20261228T091157Z\600000\details.json `
  --output docs\historical_oos\diagnostics\600000_after_blockers.json `
  --reproject-fields
```

`--reproject-fields` 只从已保存的 risk/buy/sell 结果重算字段级中文原因，不改变批准门、价格、订单、成交或盈亏。

### 5.2 买入下限、TP2 和卖出比例验证结论

本轮使用 p75 的 2,841 个成熟 T+2/T+3 事件做独立时间分段验证：

- 入场候选包括 P10/P25/P50/P75/P90、最高可接受买价及其向下 1%/2%/3%/5%；
- 盘中触达、次日开盘成交和保守不假设成交分别计数；
- 前 60% selection 选择候选，后 40% holdout 验证；
- 6 个模型/周期组均无候选通过 selection 门槛，最高可接受买价在 selection/holdout 均为 0 次开盘成交；
- 因此 `validated_entry_low=null`，不能展示固定买入下限或首选价；
- TP2、整仓/分批退出已做条件研究，但对应入场规则未验证，且分批方式没有取得可正式启用的独立 Holdout 优势；
- 所有正式 `recommended_ratio` 仍为 `null`。少数 `conditional_research_ratio` 只表示条件研究结果，不是普通模式建议。

运行验证器：

```powershell
.\.venv\Scripts\python.exe scripts\validate_decision_rules.py `
  --details data\research\historical_oos\hist_oos_20261228T091157Z\600000\details.json `
  --qfq-csv data\research\historical_oos\hist_oos_20261228T091157Z\600000\qfq.csv `
  --raw-csv data\ui_audit\600000_raw_2020_20261225.csv `
  --risk-quantile p75 `
  --output docs\historical_oos\diagnostics\600000_rule_validation.json
```

没有 raw CSV 时只能做 qfq 预研究，不能写入正式 raw 入场验证。验证报告是独立事件研究，不是共享现金组合账本，不能把其中收益或 MAE 当作组合最大回撤。

### 5.3 预测准确率不能代表盈利能力

两次报告的数据均从 2020-01-02 起，行情截至 2026-12-25；正式预测区间为 2025-01-01 至 2026-12-24，T+1 共同预测日期为 479 天。日历完整性、OHLC 检查和泄漏检查通过。

T+1 收盘价结果摘要：

| 股票 | 模型 | n | close MAE | close NMAE | 方向准确率 | 80% 区间覆盖率 |
|---|---|---:|---:|---:|---:|---:|
| 600000 | statistical_mc | 479 | 0.1150 | 0.0111 | 31.11% | 69.52% |
| 600000 | naive | 479 | 0.1139 | 0.0110 | 31.32% | 0.42% |
| 600000 | lightgbm | 479 | 0.1171 | 0.0113 | 30.48% | 70.35% |
| 600036 | statistical_mc | 479 | 0.3284 | 0.0083 | 30.27% | 91.65% |
| 600036 | naive | 479 | 0.3286 | 0.0083 | 40.29% | 0.42% |
| 600036 | lightgbm | 479 | 0.3400 | 0.0086 | 39.67% | 85.59% |

**这些数字只说明预测误差、方向或区间覆盖，不说明策略赚钱。** 当前成交稀疏，600036 的成交又来自旧 qfq 执行口径，因此不能据此比较策略盈利能力或推广到其他股票。naive 的区间宽度为 0，其覆盖率不具备与概率分布模型相同的含义。

在网页中查看时：

- 600000 无成交策略显示“无成交，收益无法评价”；只有实际平仓的具体策略才显示净盈亏和胜率。
- 600036 可在 Walk-forward 区选择 `naive|T+1|mean` 等具体策略查看逐笔模拟交易；不能把不同模型、周期、风险分位的交易混在同一胜率中。
- 每笔费用由后端按该报告的成本配置列示，净盈亏取回放记录字段。旧记录的买入股数回退会单独标注。

## 6. 用导出的历史 CSV 做预测

历史数据有三种不同用途，不要混淆：

1. **生成历史基准日预测**：把 K 线截断到 `--as-of`，重新计算特征和预测分布；可用下面的离线工具或网页历史基准日 API。
2. **验证交易规则**：用已有 Walk-forward 预测与之后真实路径检查触达、成交、MAE/MFE、费用后净收益；结果决定某字段能否从 BLOCKED 变为 VERIFIED，而不是直接给出明天的价格。
3. **评价预测质量**：用已经到期的实际收盘价计算 MAE、RMSE、方向准确率和区间覆盖率；它不等于策略收益。

回测导出的 `qfq.csv` 可以直接用于离线统计 MC 预测。下面的 `--as-of 2026-12-24` 会先截断到该日，因此不会使用 2026-12-25 的未来行情：

```powershell
.\.venv\Scripts\python.exe scripts\predict_from_history.py `
  --csv data\research\historical_oos\hist_oos_20261227T125748Z\600000\qfq.csv `
  --code 600000 `
  --as-of 2026-12-24 `
  --horizon 1 `
  --mc-sims 2000 `
  --output data\tmp\600000_forecast.json
```

预测最新可用行情之后的 T+1/T+3/T+5：

```powershell
.\.venv\Scripts\python.exe scripts\predict_from_history.py `
  --csv data\research\historical_oos\hist_oos_20261227T125748Z\600000\qfq.csv `
  --code 600000 --horizon 5 --mc-sims 2000
```

输出中的关键字段：

- `as_of`：实际使用的最后一根 K 线日期；非交易日 `--as-of` 会取之前最近交易日。
- `rows_used`：截断后送入模型的 K 线数量。
- `prediction.current_close`：基准日收盘价。
- `prediction.probabilities`：上涨/下跌/横盘概率。
- `prediction.targets.close/high/low`：目标日终点价格的 P10/P25/P50/P75/P90 与区间。
- `prediction.path`：持有期路径最高价/最低价分布；它与终点 high/low 不是同一个概念。
- `mode=OFFLINE_RESEARCH_FORECAST`：只读研究预测，不会写入 `prediction.db`。

该工具至少需要 60 根 K 线；它只负责预测，不会自动给出可买价、仓位或卖出批次。若指定历史日期，输入行虽被截断，但当前下载的 qfq 价格可能已包含事后复权调整，所以仍标记为非 Archived Strict PIT。

## 7. 在网页/API 中用历史数据预测

### 7.1 启动预测模块

在 `.env` 中设置：

```ini
PREDICTION_ENABLED=1
```

重启服务：

```powershell
.\.venv\Scripts\python.exe -m app.server --host 127.0.0.1 --port 8080
```

打开 `http://127.0.0.1:8080/prediction`。如果启用了访问认证，API 调用也需要先登录或携带正常会话凭据。

### 7.2 普通网页工作台：回测、买卖条件与历史预测

1. 启动后访问 `http://127.0.0.1:8080/prediction`，首次默认进入“普通用户模式”。
2. 输入 6 位股票代码，选择预测基准日；留空表示最新可用行情。日期不是交易日或没有数据时，页面会显示后端返回的最近可用日期。
3. 选择 `T+1 / T+2 / T+3`，输入计划资金，必要时选择 MAE 风险分位，然后点击“生成决策计划”。三个周期共用同一次后端分析，切换周期不会在浏览器另算价格。
4. 在“当前决策”中先看状态、中文理由、计划入场日、最早可卖日和预测目标日，再查看后端给出的最高可接受买价、买入股数、TP1、止损、计划退出日和 P10/P50/P90 终点情景。P50 净收益只是“中性情景”，不是概率加权期望收益。
5. 买入下限、TP2、卖出比例或期望收益没有验证时，对应指标下方会直接显示 `message_zh`、`reason_code` 和所需证据；这不是加载失败，也不应被理解为默认值 0。点击“来源”可查看后端原始字段。
6. 向下滚动到“历史 Walk-forward 验证依据”，选择模型、预测周期和 MAE 风险口径。可查看汇总、预测误差、覆盖率、历史预测与实际收盘对照，以及逐笔模拟交易。
7. 在交易表中搜索日期、模型或状态，按“已平仓/期末未平仓”筛选，或使用分页。点击“费用明细”查看后端成本分项；点击指标旁的“?”查看中文解释，点击“来源：后端字段”查看实际 JSON 值。
8. 需要原始多股票预测、OOS/PIT、模型制品、trace 和评估日志时，切换到“专业分析模式”；原有诊断内容没有删除。

对应的只读 API：

```http
GET /api/prediction/decision/center?symbol=600000&capital=30000&horizons=T%2B1,T%2B2,T%2B3
GET /api/prediction/decision/center?symbol=600000&capital=30000&base_date=2026-12-24&horizons=T%2B1,T%2B2,T%2B3
GET /api/prediction/walkforward/runs
GET /api/prediction/walkforward/report?code=600036
GET /api/prediction/walkforward/report?code=600036&strategy=naive%7CT%2B1%7Cmean
```

历史基准日的普通工作台结果是 **qfq 截断估算**：不会读取该日之后的行情或 prediction events，也不会接入该日之后的 OOS 聚合；但它不是归档 Strict PIT，不能当成“当时真实可执行决策”的证明。下方 Walk-forward 的 raw/qfq 成交口径以每只股票的 `source_run_id`、`config.trading_data_source` 和研究限制为准。

### 7.3 历史基准日多周期预测 API

`POST /api/prediction/multi-horizon` 请求示例：

```json
{
  "symbols": ["600000"],
  "base_date": "2026-06-30",
  "horizons": ["T+1", "T+3", "T+5"],
  "prediction_mode": "strict_point_in_time"
}
```

- 传 `base_date`：模拟该历史基准日；只能使用该日及之前的数据和已经成熟的标签。
- 不传 `base_date`：使用每只股票最新可用行情做当前预测。
- `horizons` 可选 `T+1/T+2/T+3/T+5/T+10/T+20`；不传时使用默认可见周期。
- 先用 `GET /api/prediction/available-dates?code=600000` 查询可用基准日。
- 若返回 `insufficient_training_data`，应增加历史数据或等待标签成熟，不应把它当成高置信度预测。

到期后调用 `POST /api/prediction/settle`，再通过 `GET /api/prediction/outcomes` 和 `GET /api/prediction/evaluation/multi-horizon` 查看实际兑现、误差和方向统计。

### 7.4 与模型训练的关系

- 回测脚本中的 LightGBM 是 expanding-window walk-forward 研究：每隔 `--refit-interval` 重训，只用于评估，不会自动保存为生产制品。
- 回测生成的 `report.json`、`details.json` 和预测结果**不会自动更新生产模型、校准器或 OOS 资格**。
- 正式训练入口是 `POST /api/prediction/models/train`，必须显式传 `training_cutoff` 和 `horizon_id`，并通过严格 PIT 数据集门禁。若返回 `BLOCKED` 或 `multitarget_strict_dataset_blocked`，说明还缺少合规快照/多目标标签，不能用研究 CSV 直接冒充生产训练数据。

## 8. 常见问题

**为什么运行后没有交易？**  
先看 `decision_diagnostics.approval_block_counts` 和 `blocked_field_reason_counts`：可能是 T+1 日期制度、预测目标日不匹配、MAE 样本不足、买入约束或次日开盘高于买价。再看 `entry_skip_reasons` / `portfolio_unfilled_by_reason`。不要只看现金账本的 0 收益，也不要为了增加成交而放宽风险门禁。

**为什么 T+1 有预测却没有卖出计划？**

T 日预测、T+1 入场时，A 股当日买入不能当日卖出；T+1 收盘预测的目标日仍是入场日，不能冒充 T+2 退出分布。请切换 T+2/T+3，或等待生成与最早可卖日匹配的新预测。

**历史回测能不能直接预测明天涨跌？**

不能把某一次回测的胜率、净收益或固定买价直接当成明天预测。未来价格来自截断到基准日后的模型预测；历史 Walk-forward 只用于评估证据、校准风险和决定哪些交易字段可展示。

**为什么分位是空的或决策显示证据不足？**  
同制品、同计算版本的历史 MAE 少于 20 条，或身份/版本不一致。此时 p50/p75/p90/p95 会置空，指定分位的决策按 fail-closed 处理。

**为什么不能把这里的收益率当成实盘业绩？**  
这是单股票、共用现金、日线 OHLC 和估算成本的研究模拟；没有完整盘口、排队、涨跌停封单、市场冲击和全市场股票池。新运行使用 raw OHLC + 已记录的公司行为账本，而当前提交包中的 600036 旧记录仍是 qfq 组合执行口径。成交样本也可能极少，不能当成实盘业绩。

**`--end` 应该怎么填？**  
填请求截止日期即可；实际最后行情以数据源返回的最新交易日为准，报告中的 `actual_date_max` 才是真正数据末日。

**测试情况如何？**  
本轮最终代码上，字段诊断、入场/退出验证、决策 UX API、MAE 接线、历史缓存/闭环、生产买卖语义和退出批次相关的 9 个测试文件共 **61 passed**；`node --check web/static/js/simple_decision.js` 与 `git diff --check` 通过。项目没有 `package.json`、Vite 或 Webpack 前端构建链，因此没有可执行的 `npm run build`。

此前完整 Windows 测试套件曾出现 `time.tzset()`、`fork` 等 POSIX 平台兼容失败；本轮没有重新取得全量 `pytest tests` 通过结果，因此只声明上述相关测试通过，不宣称全量套件通过。

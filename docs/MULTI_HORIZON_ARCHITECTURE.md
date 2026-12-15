# MULTI_HORIZON_ARCHITECTURE · 多周期预测架构

## 1. 六个预测周期（集中配置）

定义见 `app/prediction/horizons.py::DEFAULT_HORIZONS`（**唯一真源，禁止业务模块硬编码**）：

| horizon_id | trading_days | 默认展示 | 横盘阈值 | 最小成熟样本 |
|---|---|---|---|---|
| T+1 | 1 | ✅ | 0.5% | 120 |
| T+2 | 2 | ✗ | 0.7% | 120 |
| T+3 | 3 | ✅ | 0.9% | 110 |
| T+5 | 5 | ✅ | 1.1% | 100 |
| T+10 | 10 | ✗ | 1.6% | 80 |
| T+20 | 20 | ✗ | 2.2% | 60 |

新增周期（如 T+60）只需向 `DEFAULT_HORIZONS` 追加一项，引擎 / API / 前端自动适配（`horizons.resolve_horizons`、前端 `MH_ALL` 从接口读取可选）。

## 2. 交易日与目标日期

`app/prediction/trading_calendar.py`：优先 akshare `tool_trade_date_hist_sina`（含节假日）；不可用时退化为工作日近似并标注 `source=fallback_weekday`。核心：`next_trading_day(base_date, N)` 计算「基准日之后第 N 个交易日」，周末/节假日自动跳过（例：周五 2026-10-30 的 T+1 = 周一 2026-11-02）。

收益统一定义（收盘到收盘）：`expected_return = close[target_date] / close[base_date] - 1`。前端、引擎标签、兑现、回测共用同一函数。

## 3. 引擎（`app/prediction/multi_horizon.py`）

对每只股票、每个周期：
1. `resolve_base_index`：定位基准日在该股行情中的索引（默认最近交易日）。
2. `_forward_samples(N, upto)`：构造历史 N 日前向样本 `ret / mfe / mae`；`upto` 控制成熟度（模式 B 用 `base_index`，模式 A 用全量）。
3. 分位/概率：历史经验收益的 p10/p25/p50/p75/p90、`prob_up/down/flat`（按周期横盘阈值）。
4. 风险：`expected_mfe/expected_mae`（历史 N 日窗口内最大有利/不利变动均值，**基于历史统计**，非从收盘价推算）、`risk_reward_ratio`。
5. 置信度 `confidence_score`：启发式（样本充足度 + 区间离散度，∈[0,1]，**非校准概率**，文档标注）。
6. 校准：split-conformal（train 70% 定 [p10,p90]，holdout 30% 估 qhat 扩张）；样本不足→名义并标 `calibration_status`。
7. 输出严格标记：`prediction_mode / is_strict_backtest / future_leakage_guard / data_vintage_status / training_cutoff_date / feature_cutoff_date`。

## 4. 两种模式

见 `HISTORICAL_PREDICTION_MODES.md`：模式 A（当前模型回看，`is_strict_backtest=False`）/ 模式 B（严格历史时点，价格类可 `True`）。

## 5. 数据表（`app/prediction/mh_repository.py`，复用同一 prediction.db，增量建表）

- `mh_runs`：任务（run_key 幂等、模式、严格标记）。
- `mh_predictions`：每 `(symbol, base_date, horizon, mode)` 快照，`UNIQUE` 保证幂等 + **历史快照不可覆盖**（`INSERT OR IGNORE`）。
- `mh_outcomes`：实际兑现（`prediction_id` 主键幂等）。
- `mh_training`：每周期模型训练记录（预留）。

## 6. API（`/api/prediction/*`，见 MULTI_HORIZON_API.md）

`/horizons`、`/available-dates`、`/multi-horizon`、`/settle`、`/outcomes`、`/evaluation/multi-horizon`、`/history`（扩展）。

## 7. 前端

`prediction.html` 新增「多周期预测」卡片：日期选择、模式选择（当前回看 / 严格历史模拟）、六周期多选、代码输入、运行、结算；`prediction.js` 渲染「每股票×周期」表并显示模式/严格/校准/数据时点提示。

## 8. 涉及文件

```
app/prediction/trading_calendar.py     (新) A股交易日历
app/prediction/horizons.py             (新) 六周期配置
app/prediction/multi_horizon.py        (新) 多周期引擎（标签成熟度/模式/兑现/评估）
app/prediction/mh_repository.py        (新) 多周期持久化
app/prediction/multi_horizon_api.py    (新) 多周期 API
app/prediction/api.py                  (改) 并入 mh 路由 + /history 扩展
web/templates/prediction.html          (改) 多周期卡片
web/static/js/prediction.js            (改) mhRun/mhSettle/mhRender
tests/test_multi_horizon.py            (新) 回归测试
```

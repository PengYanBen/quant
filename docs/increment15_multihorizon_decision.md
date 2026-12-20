# Increment 15 — 多周期预测正确性修复与买卖决策闭环

分支：`increment13.9b-calibration-oos-closedloop`（PR #5 stacked，base=`increment13.9-decision-trading-intelligence`）。
起点 HEAD：`7a80fa9`（增量14）。

> 本轮以「用户选股+持有周期 → 解释买入/卖出价格区间、预期收益、潜在亏损及对应模型与真实证据」为产品目标。
> 重点修复影响交易决策正确性的**多周期预测错误**，落实 PIT 用途隔离，修复调度/去重，并复用既有决策引擎交付买卖决策。

## 一、发现并修复的真实问题

### P0 §三 多周期预测错误（首要问题）
- 问题：`models/statistical/baseline.py::predict_statistical` 只是**下一交易日(T+1)** 预测；而
  `production/producer.py::_default_statistical_provider` 未按 horizon 计算，导致同一份 T+1 分布被保存为 T+3/T+5 事件。
- 修复：
  - `predict_statistical(..., horizon_days=1)` 新增多周期：`horizon_days>1` 采用**多步路径模拟**（逐日按当日前收涨跌停约束、保留日内 high/low/close 联合关系与路径依赖），分别给出**终点 high/low/close 的 P10..P90** 与**持有期路径最高价/最低价分布** `path.path_max_high/path_min_low`；不同 horizon 使用各自 `horizon_days`、独立随机种子 `MC_SEED_BASE+h*1000003` 与算法版本 `mc_path_v2`。`horizon_days=1` 保持原单步行为（向后兼容）。
  - `producer._default_statistical_provider(symbol,df,model_name,horizon)` 按 `horizons.get_horizon(horizon).trading_days` 计算，`model_version` 编码 `mc_path_v2_h{N}`；`atr_baseline/naive` 也按 horizon 明确定义（ATR×√h / 随机游走退化）。
- 回归证据（真实运行）：同一股票同一预测日 600000@2026-12-18，T+1/T+3/T+5 的 statistical_mc close 分布**互不相同**：
  - T+1(mc_path_v2_h1): p10/p50/p90 = 10.238/10.41/10.599
  - T+3(mc_path_v2_h3): 10.092/10.418/10.75
  - T+5(mc_path_v2_h5): 9.997/10.424/10.863 （区间随周期扩大）

### P0 §四 PIT 用途隔离
- `prediction_events` 新增 `usage_purpose` 列（迁移+按 `pit_status` 回填，**不删除历史**）：
  `strict_pit_pass→STRICT_PRODUCTION`、`forward_observed→FORWARD_OBSERVED`、其余(含 `historical_non_pit`)→`HISTORICAL_REPLAY`。
- `create_prediction_event` 依真实 PIT 计算写入 `usage_purpose`，不信任调用方自报。
- `decision/estimate_service.py` 新增 `_is_historical_replay()`，在正式决策候选（`_event_model_block` / `_select_valid_event`）中**剔除 HISTORICAL_REPLAY 事件**；不修改 PIT 状态、不降阈值。历史事件保留在库中（可回看），只是不作为正式生产决策。

### P1 §七 调度与运行报告
- `scheduler.run_daily` 不再恒返回 ok：区分 `complete/partial/blocked/failed`，并**分阶段记录** production/maturity/oos 状态；交易日历不可用 → **BLOCKED**（不再静默放行）。
- `producer` 运行记录/逐条写入失败不再静默：未捕获→`persist_errors` 透传，`save_run` 失败→`run.error` 并降级 status。
- 去重从「先查后写」升级为**DB 原子 claim**（`store.production_event_keys` 主键 + `INSERT OR IGNORE`），并发生产不重复创建相同事件。

## 二、复用（未重造）的买卖决策能力
`decision/estimate_service.build_center_payload` + `decision_builder.build_buy/build_sell` + `risk_analyzer` + `formulas`（订单级成本/TradingCostConfig）已实现买入区间、最高可接受买入价、卖出/止盈/止损/保本/时间退出、1万/3万/5万资金情景、双边成本滑点、整手约束、ESTIMATE 分级——本轮**复用不重写**，仅保证其消费到正确的多周期分布与 PIT 用途。

## 三、真实运行（2026-12-20，真机）
- 真实行情：可达（东财 qfq，600000，最新交易日 2026-12-18）。
- production 制品：**无**（LightGBM/XGBoost 均 BLOCKED `no_production_artifact`）。
- 真实运行 produce（T+1/T+3/T+5 × statistical_mc/lightgbm/xgboost）：produced=3（statistical_mc 三周期），blocked=6（ML×3周期）。
- 真实 prediction_events 总数：4（含增量14的 1 条 mc_v1）；标签 mature/pending：0/1；OOS：0；ELIGIBLE：0。
- 决策示例（`build_center_payload("600000",capital=30000)`，真实行情，**ESTIMATE 级**）：
  - current=10.41（2026-12-18 16:11 快照）；decision_basis=statistical_baseline_only；grade=ESTIMATE。
  - T+1：买≤10.11、卖 10.41、止盈 10.496、止损 9.860、时间退出 2026-12-21；净收益率≈2.76%；
    资金 1万/3万/5万 → 900/2900/4900 股，净收益 245.9/809.7/1368.1 元。
  - T+3：买≤9.93、卖 10.422、止盈 10.581、止损 9.484、时间退出 2026-12-23；净收益率≈4.74%；
    1万/3万/5万 → 1000/3000/5000 股，净收益 466.4/1414.0/2356.6 元。
  - T+5：买≤9.8、卖 10.43、止盈 10.647、止损 9.219、时间退出 2026-12-25；净收益率≈6.21%；
    1万/3万/5万 → 1000/3000/5100 股，净收益 604.5/1828.2/3108.0 元。
  - evidence.block_reasons：`oos_sample=0 / cost=server_managed_default / price=LATEST_MARKET_QUOTE`（故仅 ESTIMATE，非 OK/LIVE_READY）。

## 四、测试
- 新增 `tests/test_increment15_multihorizon_pit.py`（13 用例）：多周期不复用、未支持周期拒绝、PIT 用途隔离、调度状态传播、日历不可用 BLOCKED、持久化失败可见、并发 claim 唯一、并发生产不重复、幂等不覆盖、整手/双边成本。
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **810 passed**（含新增 13）。

## 五、仍存在的阻塞（如实）
- 无真实 production 模型制品 → ML 模型事件与正式 OK 决策 BLOCKED；需先经 Strict 训练链产出 production 制品（当前无累计严格样本）。
- 数据滞后（周末，最新 2026-12-18）+ 无 vendor 发布时间证据 + 无 OOS/校准 → 决策仅 ESTIMATE，OOS/ELIGIBLE=0。均为数据/制品供给问题，非代码缺陷，未降阈值、未伪造。
- 前端 decision_center 已存在；本轮聚焦后端正确性与数据，未做大改 UI。

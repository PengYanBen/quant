# Increment 13.5 · 预实现审查报告（pre-audit）

- 基线 Commit：`73211e9e762908f4417f15d0dd1fb8c505ab6cbf`（branch `main`，工作树干净）
- 基线环境：Python 3.11.16 `venv`；`python -m pytest tests/ -q` → **579 passed**；`python scripts/prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**
- 审查原则：本报告只记录**当前代码真实状态**（文件:行 级），不预设修复已存在；后续实现严格遵守「不放宽 PIT/OOS 门禁」「不伪造证据」「SQLite 只做加列迁移，兼容旧数据」。

---

## 一、现有架构（prediction 子系统）

```
collector/snapshot_service.observe_and_snapshot(symbol, df, trade_date)
   ├─ save_data_snapshot_metadata(...)              # 不可变 Data Snapshot
   ├─ save_local_capture_evidence(...) + verify_...  # 本地采集证据(local_capture)，重算 hash 才算 verified
   └─ save_feature_snapshot(...)                     # Feature Snapshot（绑定 source_data_snapshot_id）

models/runner.run_all_models(df, code, event_context)
   ├─ predict_equity_bundle(...)  → statistical_mc / lightgbm / xgboost / ensemble（均 T+1 目标）
   ├─ advanced: arima / garch / egarch / hmm（并列展示，不进融合）
   └─ _record_events(out, code, ctx, started) → prediction_events.create_prediction_event(...)

prediction_events
   ├─ create_prediction_event(...)     # 落库；pit_status = compute_pit_status(evidence)
   ├─ compute_pit_status(pit_evidence) # ⚠ 信任 evidence.trusted_publish_time（调用方可控）
   ├─ resolve_vendor_evidence(event)   # ✅ 从 DB 核验 vendor_vintage / local_capture
   └─ validate_event_for_formal(...)   # 重算 PIT + 快照/绑定/时间 + 供应商证据 + 分布

decision/decision_service.compute_full_decision(...)
   ├─ server_bound: 按 prediction_event_ids 从 DB 读事件与分布
   ├─ validate_prediction(hpred)       # 分位/模型版本/校准/PIT/MAE周期
   ├─ risk_analyzer.analyze(...)       # MAE/MFE + 证据质量(P0-04)
   ├─ decision_builder.build_buy/build_sell(...)  # formulas 数学层
   ├─ horizon_selector.select(...)     # 仅 status==OK 且 buy READY 可推荐
   └─ decision_repository.save_decision(...)
```

证据仓（`phase1_store.py`）：`data_snapshot_metadata` / `feature_snapshots` / `vendor_vintage_evidence` / `local_capture_evidence` / `multitarget_labels`（含 `path_min_return_from_entry`/`path_max_return_from_entry` 路径 MAE/MFE）。

---

## 二、逐项审查结论

### P0-01 Strict PIT 信任边界 — ❌ 仍可被调用方伪造
- `prediction_events.compute_pit_status()`：
  `trusted = bool(ev.get("trusted_publish_time")) and (has_source or has_vendor_time)`
  —— **`trusted_publish_time` 来自事件证据字典，而该字段由 `create_prediction_event(..., trusted_publish_time=...)` 入参直接写入 `pit_evidence_json`**。调用方可传 `trusted_publish_time=True` 即获得 `has_trusted_publish_time=True`，进而被判 `strict_pit_pass`。
- `validate_event_for_formal()` 的 PIT 重算走 `compute_pit_status(_evidence_of(event))`，`_evidence_of` 优先读事件自存 `pit_evidence_json`——**仍然信任事件 JSON 自报的 trusted 标记**，未从 DB 重新查询 vendor 发布时间证据。
- `resolve_vendor_evidence()` 本身对 vendor_vintage/local_capture 做了 DB 校验（provider/symbol/hash/published_at<=cutoff），**但仅作为附加 issue，未参与 strict PIT 判定**；strict 由 `compute_pit_status` 的布尔决定。
- 根因：可信发布时间判定与「事件自报字段」耦合；本地 hash 验证（证明内容完整）被误用于「证明供应商发布时间」。
- 修改计划（本轮实现）：`create_prediction_event` 忽略调用方 `trusted_publish_time`（强制不据此授予 strict）；`validate_event_for_formal` 的 strict PIT 重算改为**只依据 DB 中 verified 的 vendor_vintage_evidence**（含其 `vendor_published_at`），local_capture 单独**永不**升级 strict（至多 forward_observed）。

### P0-02 正常预测入口数据快照完整性 — ⚠ 部分
- `service.predict_one()` 用 `observe_and_snapshot()` 建快照，`event_ctx` 已带 `input_data_snapshot_id/feature_snapshot_id/feature_available_at/prediction_cutoff/first_observed_at`，`trusted_publish_time` 固定 False（正确方向）。但 `data_as_of` 未显式注入 `event_ctx`（依赖 snapshot 内部），且生产状态字段（snapshot_status/feature_snapshot_status/vendor_evidence_status/local_capture_evidence_status/pit_status/prediction_event_status/distribution_status）未一次性完整汇总输出。事件创建失败仅折叠成字符串状态。
- 修改计划（本轮部分实现）：补齐 `event_ctx.data_as_of`，输出结构化 `production_status`（各项状态），事件创建异常显式记录状态而非静默。

### P0-03 T+1/T+3/T+5 真实多周期事件 — ❌ 单周期
- `models/runner.run_all_models()`/`_record_events()` 用 `ctx.get("horizon","T+1")`，**只产生一个 horizon 的事件**；且 statistical_mc/lightgbm/xgboost/ensemble 的 targets 均是**T+1 目标**。正常 `predict_one` 只传单 horizon。
- 真正多周期分布在 `multi_horizon.py`（独立任务 `start_multi_horizon_task`），但**未在正常事件链里逐周期生成事件**。
- 根因：事件生成与模型推理都锁定单 horizon。
- 修改计划（本轮实现 + 依赖真实分布）：新增逐周期事件生成入口——**仅当该周期存在真实推理分布时才建事件**，T+3/T+5 无真实分布则 `unavailable`，绝不复制 T+1 分布。

### P0-04 真实 MAE/MFE OOS 资格体系 — ⚠ fail-closed 但无 OOS 记录
- `decision_service._load_mae_mfe_provenance()`：从 `list_multitarget_labels(status="mature")` 取 `path_min/max_return_from_entry` 求均值，返回 `mae_source="matured_label_path"`、`oos_status="unverified"`。
- `risk_analyzer._provenance_check()` 要求 `mae_source ∈ OOS 集合` 且 `oos_status ∈ {valid,...}`；`matured_label_path`/`unverified` 均不满足 → `require_provenance=True` 时恒 `INSUFFICIENT`（**当前正确方向：成熟标签 ≠ OOS，不自动升级**）。
- 缺口：**没有真实 Walk-Forward OOS 评估记录表/函数**，无法产出合格 OOS MAE/MFE；无分周期（T+1/T+3/T+5）OOS 计算。
- 修改计划（本轮实现）：新增 `mae_mfe_oos` 评估记录存储与查询（真实 OOS 才写 valid）；`_load_mae_mfe_provenance` 改为优先读 OOS 记录，缺失回退 matured→unverified（保持 INSUFFICIENT）。**不**把 mature 硬改成 OOS。

### P0-05 正式决策服务器可信输入 — ❌ 大量客户端可控
- `decision_api._formal_reject`：`if not b.get("symbol") or b.get("current_price") is None: blocked` —— **current_price 由客户端传入**。
- `_compute_server_bound`：`current_price=float(b["current_price"])`、`prev_close=b.get("prev_close")`、`board=b.get("board")`、`is_st=bool(b.get("is_st"))`、`trade_date=b.get("trade_date")`、`cost_cfg=_mk_cfg(b.get("cost_config"))`、`cost_evidence=_mk_cost_ev(...)`、`market_rule_evidence=_mk_rule_ev(...)` —— **价格/规则/成本均来自客户端请求体**。
- 修改计划（本轮实现）：新增服务器端可信价格读取（依据事件的 `input_data_snapshot_id` 从 Data Snapshot 重建当日收盘/prev_close），客户端仅可提交资金/股数/风险偏好；客户端传的 current_price 与服务器端不一致时 BLOCKED。成本来自服务器端版本化配置。

### P1-01 合理买入区间 / 首选买入价 — ❌ 空
- `decision_builder._buy_price_plan()`：`reasonable_buy_low=None`、`preferred_entry_price=None`（reason `no_entry_value_model`/`no_validated_entry_model`）；`max_acceptable_buy_price = no_buy_above_price = buy_high`。
- 缺口：无「入场价值/成交概率」模型；`entry_fill_probability`、`entry_expected_net_return` 无。
- 修改计划（本轮实现）：新增**入场求解模块**，基于预测分布（close/low/high 的 P10..P90 路径）在「最大可接受价」与「合理下限」之间求 `reasonable_buy_low/high`、`preferred_entry_price`（净收益+成交机会综合），成交概率**无验证模型则标记 unknown（不为百分比）**，输出 `entry_range_status/entry_range_basis`。

### P1-02 卖出/退出策略 — ✅ 大部分已实现
- `formulas.build_exit_plan()`：breakeven/preferred_sell(P50)/take_profit_1(P75)/take_profit_2(P90)/stop_loss_price + `time_exit_date`（交易日历 `next_trading_day(trade_date,horizon_days)`）。`decision_builder.build_sell` 补 scenario_pnl / net_profit_breakdown / risk_notes / conservative_fill_order，且明确止盈止损触及概率未验证。
- 缺口：`time_exit_price` 直接取 `preferred_sell_price`（较弱）；跳空/涨跌停不可成交为文字提示而非量化。
- 修改计划（本轮小幅）：保留现有，补 `time_exit_price` 语义说明与状态；触及概率保持「未验证不显示」。

### P1-03 净收益与数学期望 — ⚠ 情景 OK，期望受门禁
- `formulas._scenarios()` P10/P50/P90 情景净收益/净利润逐项由 `order_net_pnl`（含佣金/最低佣金/印花税/过户费/双边滑点/固定费）计算，可由 inputs 复算；`decision_builder` 明确 «P50≠期望»，`expected_net_return` 仅在 `distribution_method & distribution_weights` 全时才给，否则 null。
- 缺口：期望值缺少经 OOS 验证的完整概率分布权重来源。
- 修改计划（本轮小幅）：保持期望门禁（无完整分布→null）；`net_profit_breakdown` 已含逐项成本，补 `calculation_trace` 复算入口校验。

### 决策等级 — ✅ 定义齐全
- `schemas`：`EXECUTABLE/ENTRY_RANGE_READY/MAX_ACCEPTABLE_ONLY/INSUFFICIENT_EVIDENCE/BLOCKED`；`decision_service` 末尾映射 `decision_grade`（OK→ENTRY_RANGE_READY 若 low+preferred 均非空，否则 MAX_ACCEPTABLE_ONLY；BLOCKED；其余 INSUFFICIENT_EVIDENCE）。本轮的入场求解将正确影响 `ENTRY_RANGE_READY` 判定。

---

## 三、现有测试盘点（基线）
`tests/`：`test_increment12*.py`（快照/标签/PIT/调度）、`test_increment13_decision.py`、`test_increment13_1_decision.py`、`test_increment13_2_decision.py`、`test_increment13_3_decision.py`、`test_increment13_4_decision.py`、`test_multi_horizon.py`、`test_phase1_pit_validation.py`、`test_strict_pit_gate.py`、`test_third_review_pit.py`、`test_buy_decision_math.py`、`test_phase1_labels.py`。共 579 用例全绿。

---

## 四、修改计划（文件级 · 本轮执行范围）

| 项 | 文件 | 变更 | 本轮状态 |
|---|---|---|---|
| P0-01 | `prediction_events.py` | 新增 `resolve_trusted_publish_time_from_db`；`validate_event_for_formal` 用 DB 证据重算 strict；`create_prediction_event` 不采纳调用方 trusted_publish_time | **实现 + 测试** |
| P0-01 | `collector/snapshot_service.py` | `classify_pit` 增加 strict 需 DB vendor 证据的区分（保留 forward_observed） | **实现** |
| P0-04 | `decision_service.py` / `phase1_store.py` | 新增 `mae_mfe_oos_evidence` 表与读写；`_load_mae_mfe_provenance` 优先 OOS | **实现 + 测试** |
| P1-01 | `decision/entry_solver.py`(新) + `decision_builder.py` | 入场区间/首选价求解，接入 `_buy_price_plan` | **实现 + 测试** |
| P0-05 | `decision_api.py` / `decision_service.py` | 服务器端可信价格读取（Data Snapshot 重建），客户端价不一致 BLOCKED | 部分实现 |
| P0-02 | `service.py` | event_ctx 补 data_as_of；结构化 production_status | 部分实现 |
| P0-03 | `models/runner.py` | 逐周期真实分布才建事件 | 部分（依赖 multi_horizon 真实分布） |
| P1-02/03 | `formulas.py`/`decision_builder.py` | 保持门禁，小幅语义补全 | 保持 |

> 所有改动：只加列/加表（`ALTER TABLE ... ADD COLUMN`、`CREATE TABLE IF NOT EXISTS`），向后兼容旧 SQLite 数据；不放宽任何 PIT/OOS 门禁；无真实证据一律 BLOCKED/INSUFFICIENT。

---

## 五、风险与兼容
- 迁移：新增列/表均幂等；旧库启动自动补齐，历史事件仍可读。
- 门禁：P0-01/04 变更方向为**收紧**（更少 strict / 更多 INSUFFICIENT），符合安全目标。
- 真实数据：本机无实时行情/供应商发布时间源，相关端到端链路将如实标记 BLOCKED/INSUFFICIENT，不伪造。

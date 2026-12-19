# Increment 13.9d 验收报告 — 校准身份安全与多模型交易决策闭环修复

- 基线：PR #5 HEAD `bae7bd97fdfde6438f4500ba4aa7158ae1c84a1e`
- 分支：`increment13.9b-calibration-oos-closedloop`（保持 stacked PR #5，未改 base/main、未合并、未 force push、未删历史）
- 全量测试：**735 passed**（13.9c 基线 725 + 本增量 10 净增）

---

## 1. 本轮修复了哪些真实问题（修改前均已核实存在）
- **P0-01** `calibration/store.py:get_calibration_evidence` 只过滤非空参数 → artifact_id/feature_version 缺失时 SQL 省略条件会误命中；`identity_complete` 只查 symbol+artifact_id。
- **P0-02** `artifact_registry.find_artifact_by_model` 只按 model_name/model_version/purpose 取 `created_at` 最新 → 多 feature_version/制品并存时绑定错误。
- **P1-01** `build_center_payload` 顶层 `horizons` 直接用 `stat_block["horizons"]` → 总览买卖价/收益/排序主要来自 statistical_mc。
- **P1-02** `_event_model_block` 用每周期分组第一条事件，未校验状态/日期/PIT/制品。
- **P1-03** `_event_model_block` 以 buy 对象存在与否判 status，非 buy.feasible。
- **P1-04** `_event_model_block` 恒返回 nominal_uncalibrated，不读校准证据。
- **P1-05** `_simulate_path_dist` 用历史 close 收益率模拟，high/low 实为每日收盘 max/min，冒充盘中价。

## 2. 每个问题修改的文件
- `app/prediction/calibration/store.py`（P0-01）
- `app/prediction/decision/decision_service.py`（P0-01/02 接线 `_resolve_calibration`）
- `app/prediction/models/artifact_registry.py`（P0-02）
- `app/prediction/prediction_events.py`（P0-02 持久化 `model_artifact_id`）
- `app/prediction/oos_evaluation/pipeline.py`（P0-01/02 制品解析 + feature_version 必填）
- `app/prediction/decision/estimate_service.py`（P1-01..05）
- 测试：`tests/test_increment13_9_oos_calibration_loop.py`、`tests/test_increment13_9c.py`（更新为完整身份）+ `tests/test_increment13_9d.py`（新增 9 用例）

## 3. P0-01、P0-02 是否彻底解决（含具体测试）
- **P0-01 解决**：`get_calibration_evidence` 增 `method/method_version` 过滤 + `require_full_identity=True`（9 项身份任一缺失→直接 None，fail-closed）；`identity_complete` 要求 9 项全非空；`_resolve_calibration` 按完整身份 + `method="split_conformal_time_split"/method_version="v2"` 查询。测试：`test_calibration_partial_identity_fail_closed`、`test_calibration_cross_identity_isolation`（跨股票/模型版本/制品/特征版本/方法/方法版本隔离）、`test_build_calibration_requires_feature_version`。
- **P0-02 解决**：新增 `resolve_artifact_identity(…, feature_version=…)` 返回 `OK/AMBIGUOUS_ARTIFACT/NOT_FOUND`；`find_artifact_by_model` 仅唯一时返回，否则 None（fail-closed）；`prediction_events` 持久化 `model_artifact_id`，OOS/决策优先用它、其次唯一解析，禁止串用。测试：`test_artifact_ambiguous`（同模型同版本两制品→AMBIGUOUS_ARTIFACT 且 find 返回 None）、`test_artifact_not_found_and_ok`。

## 4. 多模型是否真正进入买卖决策总览
- **是（机制已接入）**：`build_center_payload` 读真实事件→每模型 `_event_model_block` 独立输出 T+1/T+3/T+5 买卖决策；总览用 `decision_basis` + `adopted_model` 标明“采纳哪个模型”。测试 `test_overview_basis_not_real_model_when_no_events`：0 事件时 `decision_basis != "real_model"`，不得冒充。
- **本沙箱实测**：真实预测事件=0 → 6 个真实模型全部 `NO_PREDICTION`，`adopted_model=statistical_mc`、`decision_basis=statistical_baseline_only`（诚实，不让统计基线伪装多模型结论）。

## 5. 当前每个模型、每个周期状态（实测，0 事件）
- `statistical_mc`：T+1/T+3/T+5 均 `ESTIMATE_ONLY`（真实行情上的估算基线，T+3/T+5 可行，净收益排序 [T+5>T+3>T+1]）。
- `lightgbm / xgboost / arima / garch / hmm / ensemble`：所有周期 `NO_PREDICTION`（无真实预测事件）。

## 6. 校准证据是否真正参与预测区间调整
- **是（代码链路 + 测试）**：`_event_model_block` 按完整身份读 `calibration_evidence`，`validated` 且未过期且有 qhat → `_apply_qhat` 外扩 P10/P90 并重新施加涨跌停/单调/LOW≤CLOSE≤HIGH，成功才标 `split_conformal_oos_validated`；否则保留原始区间 + `nominal_uncalibrated`。测试：`test_apply_qhat_widens_and_consistent`、`test_resolve_calibration_uses_evidence`。
- 本沙箱无真实 OOS 样本 → 无 validated 校准证据 → 生产决策仍 `nominal_uncalibrated`（诚实）。

## 7. 买卖价/净收益/最大亏损是否可复算
- **可复算**：全部经 `order_buy_cost / order_sell_proceeds / order_net_pnl`（含佣金最低、印花税、过户费、双边滑点）。既有测试 `test_net_pnl_and_fees_exact`、`test_buy_price_manual_recompute`、`test_sell_plan_manual` 持续通过。

## 8. 当前真实 OOS 样本数 / 预测事件数
- `OOS_SAMPLE_COUNT=0`、`ELIGIBLE_SAMPLE_COUNT=0`、`OOS_STATUS=BLOCKED`；`prediction_events=0`。**均明确 BLOCKED，未用夹具冒充。**

## 9. 全量测试 / 远端 CI
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **735 passed, 1 warning**
- `python -m compileall -q app/ scripts/` → OK；`prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**；`node --check decision_center.js / prediction.js` → OK
- 远端 GitHub Actions：**未在远端实际运行**（沙箱无触发）；本地全量校验通过，不冒充远端 CI。

## 10. commit / 分支 / PR
- 分支 `increment13.9b-calibration-oos-closedloop`；PR #5（stacked，未合并）；commit SHA：见提交后回填（`git log -1`）。
- 未改 main、未合并、未 force push、未删历史。

## 11. 仍阻断项及原因（均为数据/凭证，非代码）
1. **真实预测事件=0** → 多模型 NO_PREDICTION、OOS BLOCKED（需生产预测管线持续产生事件）。
2. **真实 OOS 样本=0** → 校准证据库无 validated 记录、MAE/MFE 不可量化。
3. **无券商核验成本** → 成本仅 `server_managed_default`（broker_verified 需券商凭证）。
4. **无实时可执行报价** → 仅 `LATEST_MARKET_QUOTE`（报价时间来自 f86），LIVE_READY 需实时盘口+证券状态+规则完整证据。

**结论**：P0-01/P0-02 身份安全与制品绑定已彻底修复并有隔离测试；多模型决策闭环链路已打通（事件→独立决策→总览采纳模型），证据不足处一律如实 ESTIMATE/BLOCKED/NO_PREDICTION。工程链路更可信，但 0 事件/OOS 下不能说明模型已具备真实盈利能力。下一阶段：让生产预测管线持续产出真实、可追溯预测事件，积累独立 OOS 样本。

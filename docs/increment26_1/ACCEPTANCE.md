# Increment 26.1 验收记录 — 交易决策可信度修正与端到端 MVP 验收

## 一、实际修复的问题 / 文件 / 原因（DONE）
- **P0-01 校准证据严格完整身份**（`app/prediction/decision/evidence_grade.py`）
  - 原因：`grade_for_model` 用 `require_full_identity=False`，且未传 artifact_id/feature_version/calibration_version。
  - 修复：改为 `require_full_identity=True` 并完整传递 9 项身份（symbol/horizon/model_name/model_version/
    artifact_id/feature_version/calibration_version/method/method_version）；身份不齐 → 校准 None（fail-closed）；
    `identity_complete=False` 时**绝不** VERIFIED_OOS。
- **P1-01 无真实分布不得 nominal**（`evidence_grade.py` + `decision_card.py`）
  - 原因：`has_nominal_dist` 默认 True。
  - 修复：默认 False；新增 `is_valid_distribution`（P10..P90 存在/有限/单调、p50>0）；decision_card 仅当该周期
    close 分位真实有效才置 True；空/缺失/无效分布 → CANNOT_VERIFY。
- **P1-02 历史表现严格按周期**（`decision_card.py`）
  - 原因：按 model_name+model_version 取历史表现，跨周期复用。
  - 修复：`actual_performance` 改为**按该周期自身** `risk.mae_source=='oos'` 的真实前向 OOS；path_simulation/研究→None；
    绝不用 T+1 MAE 顶替 T+3/T+5。
- **P1-03 采纳非仅最高净收益**（`estimate_service.py`）
  - 原因：`_best_nr` 只按预测 net_return 选模型。
  - 修复：新增 `select_adopted_model` + `_adoption_key`（字典序，无任意权重/阈值）：优先 OOS MAE 更低 → net_rr 更高 →
    net_return（末位裁决）；无可验证 OK 模型 → 不伪造排名，回退统计基线。
- 兼容：未改 Strict PIT / ELIGIBLE / VERIFIED_RAW 门禁语义；未新增交易公式；仅 RESEARCH/ESTIMATE 呈现层。

## 二、回归测试（DONE）
- 新增 `tests/test_increment26_1_trust.py`（22 例）：P0-01 完整身份命中→VERIFIED_OOS；artifact/feature/calibration/
  horizon 任一不一致→拒绝；身份缺失→CANNOT_VERIFY；store require_full_identity；P1-01 有效/无效分布、默认 False；
  P1-02 无周期泄漏（T+1 0.01 / T+3 0.05 / path_sim→None）；decision_card 身份穿透；P1-03 低 MAE 优先、无 OK→None。
- 更新 `tests/test_increment26_decision_mvp.py` 3 例到修正后契约（显式 has_nominal_dist、完整身份、按周期表现）。

## 三、验证结果（真实执行）
- 全量 pytest：**1047 passed**（≈118s）
- prediction_selftest：**PASS=79 FAIL=0 SKIP=0**
- compileall（app/tests/scripts）：**OK**

## 四、真实端到端验收（600000，实际调用 /card 处理器）
- 命令：`.venv/bin/python scripts/increment26_1_acceptance.py`；产出 `docs/increment26_1/600000_card_full.json`
- name=浦发银行 board=main；current_price=10.64 prev_close=10.5 quote_time=2026-12-22T16:11:58（LATEST_MARKET_QUOTE）
- decision_basis=statistical_baseline_only；adopted=statistical_mc unified_mc_v15_2；best_horizon=T+5
- **整体 verification_grade=UNCALIBRATED_NOMINAL**（reasons: forward_oos_eligible=0, valid_nominal_distribution_without_validated_oos_calibration）
- 模型状态：statistical_mc=ESTIMATE(UNCALIBRATED_NOMINAL)；lightgbm/xgboost/arima/garch/hmm/ensemble 全部 **NO_PREDICTION→CANNOT_VERIFY**
- 各周期（statistical_mc，真实数据）：T+1 max_buy 10.33 / sell 10.64 / sl 10.07 / net 2.79% / rr 1.03；
  T+3 max_buy 10.15 / net 4.74% / rr 1.02；T+5 max_buy 10.03 / net 6.11% / rr 1.02；actual_performance 均 None（真实 OOS=0）
- 完整案例 T+5(target 2026-12-29)：buy_high 10.03，2900 股；P10/P50/P90 终端 10.255/10.664/11.083；
  净收益 592.9/1777.5/2991.1 元（2.04%/6.11%/10.28%）；成本含佣金(双边)/印花税/过户费/滑点；止损 9.4459；潜在亏损 2024.04(-6.75%)；breakeven 10.06
- 资金 1万/3万/5万 净收益 546.3/1777.5/3003.4 元（均 ~6.1%）

## 五、前端验收（PARTIAL / NOT RUN）
- 现状：`web/static/js/decision_center.js` 消费 `GET /api/prediction/decision/center`（该端点经 `_build_card_payload`
  已返回 `verification_grade` + `model_horizon_comparison`），页面已展示：现价/涨跌停/买卖区间/首选入场/卖出/止盈止损/
  净收益/净RR/资金收益/模型×周期净收益对比/价格+预测区间图。
- **缺口（NOT RUN）**：前端**尚未渲染**新增的 `verification_grade` 徽标与降级原因、`model_horizon_comparison` 明细；
  本轮未改前端 JS；未启动服务，**未产出真实页面截图**。该前端展示为后续增量项。

## 六、状态区分
- **DONE**：P0-01 / P1-01 / P1-02 / P1-03 代码修复 + 回归测试；全量 pytest/自检/compileall；600000 真实 E2E。
- **BLOCKED**：VERIFIED_OOS（真实前向 OOS 样本=0，需按日累积，非本轮可解）；真实模型（lightgbm 等）预测事件缺失（NO_PREDICTION）。
- **NOT RUN**：前端可信等级/对比渲染 + 截图；PR 合并。

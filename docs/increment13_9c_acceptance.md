# Increment 13.9c 验收报告 — 交易决策可信度修复与多模型预测接入

- 基线：PR #5 最新提交 `8da4a613f50406ff415ef5e1173d7b9d7717e085`
- 分支：`increment13.9b-calibration-oos-closedloop`（保持 stacked PR #5 关系，base 仍为 `increment13.9-decision-trading-intelligence`，未改 main、未 force push、未删历史）
- 全量测试：**725 passed**（PR#5 基线 718 + 本增量 7）

---

## 1. 修改前真实问题及其代码位置（开工前逐项核实仍存在）

| 编号 | 文件:位置 | 根因 |
|---|---|---|
| P0-01 | `oos_evaluation/pipeline.py` `build_calibration` | `conformal_qhat(rt)` 与 `calibrate_coverage(rt, q)` 用**同一批 `rt`** → 自校准自验证 |
| P0-02 | `calibration/store.py` `COLUMNS/verify`；`decision_service._resolve_calibration` | 证据无 `symbol`/`artifact_id`；`evidence_id`/查询不含这些 → 不同股票/制品/特征版本共享校准 |
| P0-03 | `oos_evaluation/pipeline.py` `run_oos_evaluation` | `ev = cand[0]` 只取第一个模型事件 |
| P0-04 | `decision/estimate_service.py` `_cost_cfg`；`scripts/real_closed_loop.py` | 硬编码公开费率被标 `user_confirmed`（伪造成本证据） |
| P1 多模型 | `decision/estimate_service.py` | 仅 `statistical_mc`（T+1 predict_statistical、T+3/T+5 经验分布），非多模型 |
| P1 路径 | `decision/estimate_service.py:_empirical_horizon`；`scripts/real_closed_loop.py` | h 日分布整体被裁剪到单日涨跌停带 |
| P1 报价 | `decision/estimate_service.py` | `quote_time = datetime.now()` 冒充行情时间；`recommended_horizon` 命名失真 |

## 2. 实际解决方案

- **P0-01 时间隔离**：`build_calibration` 按 `sample_date` 升序（`_pair_records` 稳定排序，**禁止随机打乱**）切分校准集/验证集（默认 0.7）；**校准集只算 qhat**，**独立验证集检验覆盖率/区间宽度/有效样本量**；每个集合样本不足→`INSUFFICIENT`，不登记 validated；证据记录 `calibration_sample_ids / validation_sample_ids / calibration_period / validation_period / method=split_conformal_time_split / method_version=v2`。
- **P0-02 完整身份**：`calibration_evidence` 新增 `symbol, artifact_id, feature_version, method_version, validation_*` 等列（幂等 `ALTER ADD COLUMN`）；`make_evidence_id` 覆盖 symbol+model+version+artifact+feature+horizon+cal_version+method+method_version；`get_calibration_evidence` 按 symbol/artifact_id/feature_version 过滤；`_resolve_calibration` 传入 `symbol` + 通过 `artifact_registry.find_artifact_by_model` 解析的 `artifact_id` + `feature_version`。`validated` 需 `identity_complete`（symbol+artifact 均非空）→ **旧证据缺身份字段不会自动升级**。
- **P0-03 全事件评价**：`run_oos_evaluation` 遍历每个标签下**所有**匹配事件（不再 `cand[0]`），每个 `prediction_event_id` 经 `_evaluate_one` 独立评价、独立 try/except（单模型失败不影响其他），`by_model` 独立分组；`evaluate` 以 `(event,label,evaluator_version)` 去重→**幂等**。
- **P0-04 成本来源真实**：`estimate_service._cost_cfg()` 与 `real_closed_loop.py` 改为 `cost_status="server_managed_default"`（`version=cn_a_share_server_managed_v1`），记录 `source=公开标准费率(程序内置估算)`、`confirmed_at=None`；绝不标 `user_confirmed`/`broker_verified`。
- **P1 多模型**：`estimate_service.build_center_payload` 读取 `prediction_events.list_prediction_events(symbol)`，按 `(model_name,model_version)` 分组、每周期独立取事件、用**该模型自己的预测分布**经 `_event_model_block → decision_builder.build_buy/build_sell` 分别计算；各模型独立查询自身 OOS（`aggregate`）与校准；**无事件的模型显式 `NO_PREDICTION`**；`statistical_mc` 为真实数据上的**显式 ESTIMATE 基线**（`computed_estimate_on_real_kline`）；绝不把不同模型 P10/P50/P90 平均冒充 Ensemble。
- **P1 多周期路径**：`_simulate_path_dist` 逐日模拟——每日按**当日前收**的涨跌停约束，记录持有期最高/最低/终点；**终点不被单日价格带裁剪**（多日可累积超单日幅度）；区分 `path_high / path_low / terminal_close`。`real_closed_loop.py` 同步：多日不再按单日带裁剪。
- **P1 报价时间**：`_real_quote_time` 读取东方财富 `f86`（unix 秒）；缺失→`None`，`price_class=UNKNOWN`、`quote_time_source=UNKNOWN`，**不用 now() 冒充**。
- **P1 命名**：`recommended_horizon` → `estimated_horizon_ranking`（未验证排序）+ `estimated_best_horizon`；明确“非最佳投资周期”。

## 3. 修改文件清单
- `app/prediction/calibration/store.py`（P0-02）
- `app/prediction/oos_evaluation/pipeline.py`（P0-01、P0-03）
- `app/prediction/decision/decision_service.py`（P0-02 接线 `_resolve_calibration`）
- `app/prediction/decision/estimate_service.py`（P0-04、P1 多模型/路径/报价/命名）
- `scripts/real_closed_loop.py`（P0-04、P1 路径）
- `web/static/js/decision_center.js`（前端：多模型对比、estimated_horizon_ranking、报价时间 UNKNOWN）
- `tests/test_increment13_9_oos_calibration_loop.py`（更新为时间隔离+完整身份+多模型全事件）
- `tests/test_increment13_9c.py`（**新增** 6 用例）

## 4. 各模型预测是否真正接入决策中心
- **接入机制已实现**：决策中心从真实预测事件按 model 独立读取分布并独立计算每模型决策；无事件模型显示 `NO_PREDICTION`；不混算、不平均冒充。
- **实测**：本沙箱 `prediction_events` 库中 **0 条真实预测事件** → 6 个真实模型（LightGBM/XGBoost/ARIMA/GARCH/HMM/Ensemble）均如实显示 `NO_PREDICTION`；仅 `statistical_mc`（真实 kline 上计算的 ESTIMATE 基线）给出数值。**这是数据缺失导致的诚实结果，非代码未接。**

## 5. 每周期买入/卖出/收益链路是否打通
- 是。每周期（T+1/T+3/T+5）：`build_buy`（最高可接受买入价/区间/止损/股数/净收益/净RR/场景）→ `build_sell`（首选卖出/止盈1/止盈2/止损/保本/时间退出/情景净收益/成本明细）→ 1/3/5 万资金净收益，全部经 `order_buy_cost/order_sell_proceeds` 可复算；T+3/T+5 用逐日路径模拟分布。

## 6. 校准集与验证集是否真正隔离
- 是。`build_calibration` 时间升序切分，`calibration_sample_ids` 与 `validation_sample_ids` **不相交**（测试断言 `isdisjoint`），且校准集全部早于验证集（测试断言 `calibration_period` 末 < `validation_period` 首）。qhat 仅用校准集、覆盖率仅用验证集。

## 7. OOS 样本来源
- 只来自 `prediction_events`（服务器端预测事件）+ `phase1_store` 成熟标签，经 `evaluation_service.evaluate`（validator fail-closed）生成；不合成、不夹具进入正式统计（`is_test_fixture` 排除）。

## 8. 真实 OOS 样本数量
- 实测 `overview`：`OOS_SAMPLE_COUNT=0, ELIGIBLE_SAMPLE_COUNT=0, OOS_STATUS=BLOCKED`。**真实 OOS 样本为 0 → 明确 BLOCKED**（不放宽、不伪造）。

## 9. 测试结果（实际运行）
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **725 passed, 1 warning**
- 本增量：`tests/test_increment13_9c.py`（6）+ 更新后 `test_increment13_9_oos_calibration_loop.py`（7）→ **13 passed**
- `python -m compileall -q app/ scripts/` → OK
- `python scripts/prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**
- `node --check web/static/js/decision_center.js`（及 prediction.js）→ OK

## 10. Git / 分支 / PR / CI
- 分支：`increment13.9b-calibration-oos-closedloop`；base：`increment13.9-decision-trading-intelligence`（PR #5 stacked，不改 main、不 force push、不删历史）
- PR：更新 PR #5（不合并）
- 本增量 commit：见下方提交哈希（提交后回填）
- CI：真实 GitHub Actions 需推送后由远端触发；本沙箱内本地全量校验（725 passed/compileall/selftest/node）通过。

## 11. 仍未解决的问题及真实原因
1. **真实多模型预测事件缺失**：沙箱 `prediction_events` 为 0 → 6 模型均 `NO_PREDICTION`、OOS BLOCKED。**需真实预测生产管线生成事件**（代码链路已就绪）。数据问题，非代码。
2. **无券商核验成本**：成本为 `server_managed_default`（程序内置估算）；broker_verified 需券商账户/凭证。
3. **无实时可执行报价**：仅有行情源最新报价（LATEST_MARKET_QUOTE，报价时间来自 f86）；LIVE_EXECUTABLE_QUOTE 需实时盘口+证券状态+交易规则完整证据。
4. **校准证据库无真实数据**：schema/时间隔离/身份已就绪，但无真实 OOS 残差可登记 validated。
- 结论：**证据不足即如实 BLOCKED/ESTIMATE**，未放宽任何门禁；真实数据/凭证到位后，同一链路即可自动产出正式买卖价与净收益。

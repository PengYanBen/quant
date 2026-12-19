# Increment 13.9 收尾 — 校准证据库 + 真实 OOS 生产闭环

> 目标：打通「预测事件 + 成熟真实标签 → OOS 评估 → 校准证据 → 决策校准状态」这条链，
> 让 13.9 主报告里被证据门禁阻断的正式决策，在**真实数据就绪**后能自动升级为「已校准 / 可评估」，
> 而不是人工改状态。**不放宽任何门禁、不伪造 OOS/合成数据。**

## 1. 本轮做了什么

### A. 校准证据库（`app/prediction/calibration/store.py`，新增）
- 新增 SQLite 表 `calibration_evidence`（位于 `PREDICTION_DB_PATH`，幂等迁移）。
- 字段：`evidence_id / model_name / model_version / feature_version / horizon / calibration_version /
  method / alpha / nominal_coverage / calibrated_coverage / sample_count / sample_period /
  qhat_json / status / certified_at / expires_at / created_at`。
- `get_calibration_evidence(model_name, model_version, horizon, calibration_version, feature_version)`
  返回**最近一条**匹配证据，带 `validated`（status==validated 且未过期）与 `expired` 语义。
- `register_evidence()`：登记时缺省用 `PREDICTION_CALIBRATION_TTL_DAYS` 计算 `expires_at`。
- `calibration/__init__.py` 暴露 `get_calibration_evidence` 等，供 `decision_service._resolve_calibration` 直接调用。

### B. 真实 OOS 生产闭环（`app/prediction/oos_evaluation/pipeline.py`，新增）
- `run_oos_evaluation(symbol, horizon)`：枚举**成熟真实标签**（`phase1_store.list_multitarget_labels`）
  与**预测事件**（`prediction_events.list_prediction_events`），按 `(symbol, horizon, anchor_date==event.data_as_of)`
  匹配，逐对调用 `evaluation_service.evaluate`（validator 全程 fail-closed），生成 OOS 记录。
  模型制品 artefact 由 `artifact_registry.find_artifact_by_model` 解析 `artifact_id` → validator 可信重读（P0-05）。
- `build_calibration(symbol, horizon, model_name, model_version, ...)`：读取该组 **ELIGIBLE** OOS 记录，
  用 `calibration/conformal.py` 的 split-conformal 计算每目标 `qhat` 与覆盖率；
  `sample_count >= PREDICTION_CALIBRATION_MIN_SAMPLES` 且 `calibrated_coverage >= 1-alpha` → 登记 validated 证据；
  否则 `INSUFFICIENT`（绝不登记虚假证据）。

### C. 模型制品按名解析（`models/artifact_registry.py`，改）
- 新增 `find_artifact_by_model(model_name, model_version, purpose="production")`，供 OOS 闭环把事件↔可信制品对应。

### D. 决策层真实使用校准证据（`decision/decision_service.py`）
- `_resolve_calibration` 原本已预留 `get_calibration_evidence` 钩子；本轮 store 就位后，
  一旦存在 validated 且未过期证据 → `calibration_status=split_conformal_oos_validated`、`calibration_expired=False`
  → `_calib_ok()=True`（未验证/过期仍为 `nominal_uncalibrated`，不退让）。

### E. 新增只读/受控 API（`oos_evaluation/api.py`）
- `POST /api/prediction/oos/run?symbol=&horizon=&limit=` → 跑真实 OOS 闭环评估。
- `POST /api/prediction/oos/calibrate?symbol=&horizon=&model_name=&model_version=&...` → 由 ELIGIBLE OOS 生成/登记校准证据。
- `GET  /api/prediction/oos/calibration?model_name=&horizon=` → 查询校准证据库。

## 2. 数据库迁移
- 新增表 `calibration_evidence`，`CREATE TABLE IF NOT EXISTS` + 逐列 `ALTER TABLE ADD COLUMN`，**幂等**，不改动历史表/数据。

## 3. 验证（实际运行）
- 新增 `tests/test_increment13_9_oos_calibration_loop.py`（6 用例）：校准证据库读写/过期、build_calibration 生成 validated 证据、样本不足→INSUFFICIENT、`_resolve_calibration` 真实使用证据→已校准、过期→未校准、`run_oos_evaluation` 端到端闭环产 ELIGIBLE。
  → **6 passed**
- 全量：`PREDICTION_ENABLED=1 pytest tests/ -q` → **718 passed**（此前 712 + 本链 6）
- `python -m compileall -q app/` → OK；`python scripts/prediction_selftest.py` → PASS=82 FAIL=0 SKIP=0
- 空库（真实无数据）诚实行为：
  - `run_oos_evaluation()` → labels=0 events=0 eligible=0
  - `build_calibration('600000','T+1','lightgbm','v1')` → `INSUFFICIENT: insufficient_samples(0<20)`
  - `calibration.list_evidence()` → 0 条
  （即：无真实数据时不产出任何虚假校准/评估。）

## 4. 现在如何解锁正式决策（真实数据就绪后）
1) 系统产生真实 `prediction_events`（含分布/快照/PIT）与对应**成熟真实标签**（含 vendor evidence、label_available_at）；
2) 训练产物经 `multitarget.train_and_persist_artifact` 登记到 `model_artifacts`；
3) 调 `POST /api/prediction/oos/run` → 生成 ELIGIBLE OOS 记录；
4) 调 `POST /api/prediction/oos/calibrate` → 样本/覆盖达标则登记 validated 校准证据；
5) 决策 `_resolve_calibration` 自动变为 `split_conformal_oos_validated`、`_calib_ok=True`；
   `_load_mae_mfe_provenance_from_oos` 也因 OOS 样本达标而产出真实 MAE/MFE。
→ 至此 13.9 主报告 §15 的“无 OOS 样本 / 无校准证据”两项阻断被真实数据解锁。

## 5. 目前仍然 BLOCKED 的真实原因（未放宽门禁）
- 本沙箱**无任何真实 `prediction_events` 与成熟标签**（labels=0/events=0），故闭环仍 BLOCKED：
  这是数据问题，不是代码问题。链路已就绪，数据一到位即可产出 ELIGIBLE OOS 与 validated 校准证据。
- 此外，正式「可执行」还需：券商核验成本（broker_verified）+ 实时可执行报价（LIVE_EXECUTABLE_QUOTE）。

## 6. 下一阶段
- 接入真实行情/预测生产（生成 prediction_events）与真实标签供应商证据（生成成熟 labels），跑通一次真实闭环。
- 接入券商核验成本与实时报价，让 `execution_price_status` 可达 `LIVE_READY`。
- 前端决策中心 Section 7（六模块 ECharts + 计算依据下钻）。

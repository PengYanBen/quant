# Increment 13.9e 验收报告 — 预测事件制品身份可信校验与 OOS 隔离修复

- 基线：PR #5 HEAD `e019bd7f507973cebf1c6021febc69636ee89ed2`
- 分支：`increment13.9b-calibration-oos-closedloop`（stacked PR #5，未改 main、未合并、未 force push、未删历史）
- 全量测试：**749 passed**（13.9d 基线 735 + 本增量 14 净增）

---

## 0. 对诊断报告的准确性评估（应要求逐条核实，含反驳）

我逐条对照了 13.9d 实际代码。结论：报告抓到的「决策中心路径」问题大多属实，但对「OOS / 校准 / 时间顺序」的若干描述**与代码事实不符**，下面如实反驳。

### 属实、已修复
| 报告论断 | 核实结果 |
|---|---|
| `_event_model_block` 信任 `model_artifact_id` 仅靠存在性 | **属实**：`ar.get_artifact(ev_aid)` 只查存在，不核对 model/version/feature/purpose。已用统一校验修复。 |
| `_select_valid_event` 只排除 BLOCKED，FORWARD/HISTORICAL/UNKNOWN 可进决策甚至标 OK | **属实**（决策路径）：已改为按 `classify_evidence_mode` 严格分级，非 STRICT_PIT 不得标 OK。 |
| `_model_oos` 未传 feature_version/calibration_version | **属实**：`aggregate` 支持但未传，会混不同特征/校准版本。已传 + 增 `model_artifact_id` 过滤。 |
| `create_prediction_event` 不校验 `model_artifact_id` | **属实**：写入不核对制品身份。已加写入时 fail-closed 校验。 |

### 不属实 / 过度表述、予以反驳（未改，因代码已正确）
1. **「OOS 也只检查 artifact_id 是否存在，没有完整核对制品身份」— 不属实。**
   `oos_evaluation/validator.py`（增量 13.9 的 P0-05）早已按 `artifact_id` 从可信注册表重读身份，并对 `model_name/model_version/training_cutoff/training_dataset_fingerprint/artifact_purpose` 逐一比对，不一致→`artifact_identity_mismatch`（REJECT），非 production→`model_not_production_purpose`（BLOCK）。真正只查「存在性」的是**决策中心** `_event_model_block`，本次已修。报告把 OOS 与决策中心并列断言为同一缺陷，不准确。
2. **「validator 只排除 BLOCKED」— 不属实。**
   `validator.validate` 通过 `classify_evidence_mode(event)` 强制 `STRICT_PIT`，`LIVE_OBSERVED/NONE` 一律 BLOCK（`pit_not_strict`/`pit_not_strict_only_live_observed`）。「只排除 BLOCKED」的是**决策中心** `_select_valid_event`（本次已修），非 validator。
3. **「build_calibration 即使 _resolve_artifact_id 返回 None 仍可能登记 validated」— 部分不准确。**
   自 13.9d 起，`calibration/store.get_calibration_evidence` 的 `identity_complete` 要求 9 项身份（含 `artifact_id`）全非空，缺失 artifact 的记录**无法被消费为 validated**（返回 validated=False）。报告暗示存在「可被消费的 validated 漏洞」，实际没有；存在的只是「DB 里写了 status 文本但未显式 gate」的一致性瑕疵。本次仍补了显式 gate（resolve 失败→INSUFFICIENT，不写库），属收紧而非修漏洞。
4. **「事件时间顺序验证缺失」— 部分覆盖。**
   `create_prediction_event` 已校验 `feature_available_at≤prediction_started_at≤prediction_completed_at`（写入时）；`validator` 已校验 `prediction_cutoff<label_available_at` 与 `training_cutoff<prediction_cutoff`。真正缺口是**决策路径**未校验 `prediction_cutoff` 存在且 ≤ 分析日期，本次已补（含时间顺序兜底）。

结论：本增量修复的是「决策中心路径」的真实缺口，并补了写入时校验与校准显式 gate；未对 OOS validator 做重复改造（它本就完整核对身份与 Strict PIT）。

## 1. 修改前问题 → 实际解决方案（文件 / 函数）
- `models/artifact_registry.py`：新增 `resolve_and_validate_event_artifact()`（存在性 + model_name/model_version/feature_version 一致性 + production 用途；无 aid→唯一解析，多候选→AMBIGUOUS）。P0-01。
- `prediction_events.py:create_prediction_event`：写入时校验 `model_artifact_id`（未登记/身份不一致/非 production → `PredictionEventError`）。P0-01。
- `oos_evaluation/pipeline.py`：`_resolve_artifact_id` 改用统一校验；`build_calibration` 制品未解析→INSUFFICIENT（不写 validated）。P0-01/P1-03。
- `oos_evaluation/repository.py` + `aggregation_service.py`：`list_evaluations`/`aggregate` 增 `model_artifact_id` 过滤。P1-02。
- `decision/estimate_service.py`：`_model_oos` 传 feature_version/calibration_version/model_artifact_id（P1-02）；`_select_valid_event` 增 prediction_cutoff/时间一致性（P1-04）；`_event_model_block` 统一制品校验 + `classify_evidence_mode` 严格 PIT 分级（P1-01），非 STRICT_PIT 可行→`ESTIMATE` 不标 OK。

## 2. artifact 身份验证测试（`tests/test_increment13_9e.py`）
正确匹配→OK；model_name/version/feature_version 不一致→REJECT；非 production→BLOCKED；未登记→REJECT；无 aid 唯一解析→OK；多候选→AMBIGUOUS；OOS 与决策中心同事件→一致 verdict；`create_prediction_event` 不一致→抛错。全部通过。

## 3. PIT 状态验证结果
`classify_evidence_mode` 分级 STRICT_PIT/LIVE_OBSERVED/NONE。测试 `test_non_strict_pit_cannot_be_ok`：同一事件 NONE→状态≠OK（ESTIMATE/INSUFFICIENT），STRICT_PIT→OK。BLOCKED/UNKNOWN/历史非 PIT 均不能冒充严格验证。

## 4. OOS 完整身份隔离结果
`test_oos_full_identity_isolation`：feature_version=fv1/fv2 各自 sample_count=1、合并=2；`model_artifact_id` 过滤 A1→1、A2→0。不混特征/校准/制品。

## 5. 校准证据完整身份登记结果
`test_build_calibration_blocks_without_artifact`：无制品→INSUFFICIENT、reason 含 artifact、且无 validated 证据落库。

## 6. 时间一致性验证结果
`test_select_valid_event_rejects_future_or_missing_cutoff`：未来 cutoff、缺失 cutoff 均被排除，仅有效事件被选中。

## 7. 全量测试 / 自测 / 前端 / 远端 CI
- 全量 `PREDICTION_ENABLED=1 pytest tests/ -q` → **749 passed, 1 warning**
- `compileall -q app/ scripts/` OK；`prediction_selftest.py` → **PASS=82 FAIL=0 SKIP=0**；`node --check decision_center.js/prediction.js` OK
- 远端 GitHub Actions：沙箱未触发，未用本地测试冒充远端 CI。

## 8. 当前真实预测事件数 / 真实 OOS 数量
- `prediction_events=0`；`OOS_SAMPLE_COUNT=0`、`ELIGIBLE=0`、`OOS_STATUS=BLOCKED`。**未用夹具冒充。**

## 9. commit / 分支 / PR
- 分支 `increment13.9b-calibration-oos-closedloop`；PR #5（stacked，未合并）；commit SHA 见提交后回填。

## 10. 尚未解决问题及原因
1. 真实预测事件=0 → 多模型 NO_PREDICTION、OOS BLOCKED（需生产预测管线持续产出事件）。
2. 真实 OOS 样本=0 → 校准证据库无 validated、MAE/MFE 不可量化。
3. 无券商核验成本 → 仅 `server_managed_default`。
4. 无实时可执行报价 → 仅 `LATEST_MARKET_QUOTE`。

**结论**：P0-01（统一制品身份校验，含写入时校验）与 P1-01/02/03/04 的**决策路径**缺口已修复并有测试；对报告里「OOS/校准/时间顺序」的不准确描述，已按代码事实反驳并说明未重复改造的原因。证据不足处一律如实 ESTIMATE/BLOCKED/NO_PREDICTION，未放水、未合成。

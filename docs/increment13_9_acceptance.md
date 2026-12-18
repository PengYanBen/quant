# 增量13.9 验收报告（部分交付，诚实标注）

> 基线 HEAD 142886d（PR #2 已于上一轮按用户指令合并入 main；本轮从 142886d 新建开发分支，不再改动 main）。

## 一、本增量已实现（含真实测试）
### P0-01 Prediction Event 状态协议统一
- 新增 `app/prediction/event_status.py`：统一 created/produced/completed/failed 枚举 +
  is_producible_status / is_failed_status；PRODUCIBLE 集合兼容历史 ok/done/valid/success/ready。
- `models/runner.py`：_record_events 使用 `event_status.DEFAULT_PRODUCED_STATUS`（唯一来源）。
- `oos_evaluation/validator.py`：状态改用统一协议（含 produced）；失败状态明确拒绝；
  合法状态仍强制校验预测分布 + 快照（不允许仅凭状态白名单放行）。

### P0-04 严格时间 fail-closed
- validator 新增 `_strict_ts`：epoch 视为 UTC；字符串必须带时区；不可解析/无时区 → BLOCKED。
- 强制：training_data_available_at <= training_cutoff < prediction_cutoff < label_available_at；
  label_observed_at >= prediction_cutoff；不再因 None 跳过时间比较。

### P0-05 模型专属决策风险
- `decision_service._load_mae_mfe_provenance_from_oos` 精确按
  symbol+horizon+model_name+model_version+feature_version+calibration_version 聚合，绝不跨模型/版本/周期混合。
- MAE / MFE / sample_count / sample_period 任一缺失 → 返回 {}（→ INSUFFICIENT），绝不用 0/默认值冒充。
- trace 增加 oos_evaluation_ids / oos_sample_count / path_mae / path_mfe / risk_evidence_fingerprint / prediction_event_id。

## 二、测试
- 新增 `tests/test_increment13_9_oos_integrity.py` **13 项全 PASS**（含真实 create_prediction_event 的 produced 事件集成测试）。
- 全量回归：`PREDICTION_ENABLED=1 pytest tests/ -q` → **702 passed, 1 warning, 0 failed**；`compileall app` OK。

## 三、未完成（诚实，未伪造）
- P0-02 完整 Model Artifact Provenance Repository（artifact_id 反查 / parameters_hash / dependency_versions / ensemble 权重持久化）——未做。
- P0-03 标签证据结构完整迁移与真实证据核验（multitarget_labels 新列 + label_engine 生成真实供应商/观测时间）——未做；validator 仍要求显式真实来源，缺失即 BLOCKED。
- P1-01 自动批量评估任务——未做。
- P1-02 OOS 不可变/重试（evidence_fingerprint + attempt）——未做。
- P1-03 聚合统计规范化（归一化 MAE / 分目标覆盖率 / 最小样本配置）——未做。
- P1-04 Compare 训练追溯补全——未做。
- P1-05 决策数据契约——未做。

## 四、真实数据诚实声明
- 真实 OOS 样本 = 0；OOS_STATUS = BLOCKED；不产出任何买卖价。
- 合成/夹具仅验证门禁逻辑（is_test_fixture=1，排除出正式统计），不代表真实市场验证。

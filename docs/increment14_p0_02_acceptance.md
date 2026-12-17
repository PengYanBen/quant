# 增量14.0 部分交付：P0-02 服务端模型产物溯源（Model Artifact Provenance Repository）

> 基线 HEAD dfd395a（branch increment13.9-oos-evidence-integrity，PR #3 Open）。本轮聚焦 P0-02。

## 已实现（含真实 SQLite 集成测试）
### Model Artifact Provenance Repository
- 新增 `app/prediction/model_artifact_registry.py`：SQLite `model_artifacts` 不可变溯源表
  （model_artifact_id / model_name / model_version / artifact_purpose / algorithm_version /
   parameters_hash / training_cutoff / training_dataset_fingerprint / training_data_available_at /
   feature_version / feature_schema_version / artifact_content_hash / dependency_versions /
   component_artifact_ids / component_models / weights_version / weights_hash /
   ensemble_algorithm_version / status / created_at）；register（幂等）/get。
- `prediction_events`：新增 `model_artifact_id` 列（建表/迁移/签名/落库），Event 绑定真实产物。
- `oos_evaluation/validator.py`：新 `_resolve_model_evidence` —— 事件带 model_artifact_id 时
  **服务端反查产物**，核验 model_name/model_version 一致、feature_version 一致、purpose 为 production、
  status 有效、training_cutoff < prediction_cutoff、指纹存在、Ensemble 组件/权重、统计基准算法版本+参数；
  **忽略调用方 model_info**；查不到产物 → BLOCKED；`require_artifact_provenance=True` 时无 artifact_id 也 BLOCKED。
- `models/runner.py`：为可用模型登记产物并回填 `model_artifact_id` 到预测事件（best-effort，失败不阻断预测）。

## 测试
- 新增 `tests/test_increment14_p0_02_model_artifact_provenance.py` 11 项全 PASS
  （有效产物通过/产物不存在/无artifact_id且require/版本错配/特征错配/指纹缺失/训练截止晚于预测/fixture用途/
   统计基准合法/调用方伪造model_info被忽略）。
- 全量回归 `pytest tests/ -q` → 719 passed, 1 warning, 0 failed；compileall OK。

## 未完成（诚实，未伪造）
- P0-03 真实标签证据链（multitarget_labels 证据列迁移 + Vendor Vintage/Local Capture 服务端重读核验 +
  label_engine 真实可用时间）——未做；当前 validator 仍基于标签字段+显式来源判定，真实证据 DB 重核未接。
- P1-A 分目标覆盖率、P1-B 批量修复、P1-C 调度接入、P1-D fingerprint 全覆盖——未做。
- 真实 OOS 样本=0；OOS_STATUS=BLOCKED；无真实 vendor 发布时间/历史实时预测配对。

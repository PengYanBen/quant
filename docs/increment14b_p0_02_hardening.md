# 增量14.0b · P0-02 模型产物门禁加固 + 正式 OOS 入口修复（验收）

> 基线 HEAD eb33167（branch increment13.9-oos-evidence-integrity，PR #3 Open）。在 14.0 P0-02 上做第二轮安全加固，非重写。

## 已修复（对应 14.0b 审查项）
- **P0-01 正式门禁强制**：`evaluation_service.evaluate(fixture_mode=False)` 固定 `require_artifact_provenance=True`，正式路径**忽略调用方 model_info**（传 None）；batch 生产路径（fixture_mode=False）同受约束；仅隔离 fixture 测试可用非正式模式。缺 artifact_id → BLOCKED；伪造 model_info 无法通过。
- **P0-02 显式模型类型**：`model_artifacts` 新增 `model_family/model_type/provenance_policy`；Validator 按显式 `model_type`(ML/STATISTICAL/ENSEMBLE) 分规则，**不再靠"字段是否为空"推断**；ML 训练证据缺失不得被误判为统计模型。Ensemble 组件从服务端 Registry 逐个反查存在性。
- **P0-03 用途白名单**：正式只接受 `artifact_purpose == production`，research/development/fixture/backtest/synthetic/test/unknown/null 全部 BLOCKED。
- **P0-04 版本绑定**：特征版本/Feature Schema/Source Data Snapshot 从服务端 Feature Snapshot 核验；事件 feature_snapshot 必须存在、symbol 一致、source_data_snapshot_id 与事件 input_data_snapshot_id 匹配；版本缺失/不符 → BLOCKED。
- **P1-01 Registry 不可变+内容哈希**：区分 artifact identity 与 artifact_content_hash（规范化 JSON 全字段 SHA-256）；同 identity 同内容幂等、内容不一致 → ArtifactConflictError（不静默覆盖/回退）。
- **P1-02 Evidence Fingerprint**：纳入 model_artifact_id/artifact_content_hash/parameters_hash/model_type/provenance_policy/feature_schema_version/component ids/weights_hash 等。
- **P1-03 Runner 登记状态**：`_record_events` 记录 `artifact_registration_status`；Ensemble 组件未齐（<3）不生成产物；model_version=unknown 被正式校验拒绝。

## 测试（本次实际执行）
- `tests/test_increment14_p0_02_model_artifact_provenance.py` **16 项全 PASS**
  （Registry 幂等/冲突、ML/STATISTICAL 通过、产物不存在/缺 artifact_id/版本错配/指纹缺失/训练截止晚于预测/用途白名单/model_type 缺失/ML 训练缺失不误判为统计/特征快照错配、正式 evaluate 缺产物/伪造 model_info/正常闭环）。
- 全量回归 `pytest tests/ -q` → **724 passed, 1 warning, 0 failed**；`compileall app` OK。

## 诚实边界 / 未完成
- 真实 OOS 样本=0（无 vendor 发布时间源、无历史实时预测-标签配对）；OOS_STATUS=BLOCKED，不产出买卖价。
- P0-03 标签证据 DB 重核迁移仍为遗留（validator 基于字段+显式来源判定）；真实 vendor/local capture 的 DB 重读核验未接。

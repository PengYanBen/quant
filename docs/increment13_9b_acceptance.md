# 增量13.9b 验收：P1-02 不可变/可重试 OOS 记录 + P1-01 批量评估服务

## 已实现（含真实测试）
### P1-02 OOS 记录不可变 + 可重试（证据指纹）
- schemas: 新增 evidence_fingerprint / evaluation_attempt_id / evidence_revision 列。
- repository: 幂等键升级为 (prediction_event_id, label_id, evaluator_version, evidence_fingerprint, calculation_version)；
  旧 uq_oos_eval 索引 DROP 后建 uq_oos_eval_v2；旧数据补列迁移，不覆盖历史。
- evaluation_service: 每条记录计算 evidence_fingerprint（覆盖预测分布/快照/标签内容/模型证据/计算版本）；
  同证据幂等、证据变化→新记录且保留旧记录（含早期 BLOCKED）。
- path_mae 定义修正：MAE = max(0, -path_min_return_from_entry)（path_min 为正说明无不利→MAE=0，不把正收益当负风险）。

### P1-01 批量评估服务（自动发现→配对→评估→不可变记录→批次留痕）
- 新增 batch_evaluation_service.py：按 symbol+horizon+anchor_date 精确配对成熟标签与预测事件；
  逐对调用 evaluation_service.evaluate；单对失败隔离（可重试）；批次摘要持久化到 oos_eval_batch_runs。
- 无模型产物溯源（P0-02 未做）时默认 BLOCKED（诚实），fixture 隔离。

## 测试
- 新增 tests/test_increment13_9b_oos_batch_immutable.py 6 项全 PASS（幂等/证据变新记录/BLOCKED后修复新记录/批量配对/默认BLOCKED/日期不匹配不配对）。
- 全量回归 pytest -q → 708 passed, 1 warning；compileall OK。

## 仍未完成（诚实）
- P0-02 Model Artifact Provenance Repository（服务端产物反查）——未做。
- P0-03 标签证据完整迁移与真实供应商时间核验——未做。
- Entry/Exit Price Solver 的"真实证据驱动"定价、Net P&L 端到端、真实回测、Dashboard——受真实 OOS 数据缺失阻断，未接入真实数据；现状 fail-closed 输出 NO_TRADE/INSUFFICIENT。
- 真实 OOS 样本=0；OOS_STATUS=BLOCKED。

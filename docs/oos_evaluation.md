# 增量13.8 · 独立 OOS Evaluation 证据体系

> 目的：让系统能基于**真实历史样本外（OOS）预测结果**判断多模型/多周期的预测可靠性，
> 并让正式买卖决策只引用**真实 OOS 聚合结果**中的 MAE/MFE；证据不足一律 BLOCKED。

## 1. 设计原则（fail-closed）
- 本机/离线环境**没有真实 OOS 样本**，因此交付状态为 `OOS_SAMPLE_COUNT=0 / ELIGIBLE=0 / OOS_STATUS=BLOCKED`——这是**正确交付**，不是失败。
- 不使用 synthetic / historical_backfill / 成熟标签直接冒充 OOS；不放宽 Strict PIT 门禁；不通过改 source/status 字符串绕过。
- `label_available_at` 缺失或无「供应商发布时间 / 可核验实际观测」证据时，不得生成有效 OOS 样本。
- 不同模型 / 周期 / 版本严格分组，绝不混合求平均。

## 2. 模块结构（`app/prediction/oos_evaluation/`）
| 文件 | 职责 |
|---|---|
| `schemas.py` | 字段定义 / 状态枚举（ELIGIBLE/BLOCKED/REJECTED）/ 记录构造 |
| `repository.py` | 不可变持久化 `oos_evaluations` 表；幂等（同 event+label+evaluator_version 不覆盖） |
| `validator.py` | **服务器端重读核验**的准入验证器（不信任调用方传入状态） |
| `evaluation_service.py` | 评估计算（MAE / Pinball / 覆盖率 / 路径 MAE-MFE / 收益语义分离） |
| `aggregation_service.py` | 只聚合 ELIGIBLE 真实样本，按维度严格分组；`overview()` 只读总览 |
| `api.py` | 只读查询路由 `/api/prediction/oos/{overview,aggregate,groups}` |

## 3. 数据表 `oos_evaluations`（不可变）
- 身份：evaluation_id / prediction_event_id / label_id / symbol / horizon
- 模型：model_name / model_version / model_artifact_id / model_training_cutoff / training_dataset_fingerprint / artifact_purpose / feature_version / feature_schema_version / calibration_version
- 预测：prediction_started_at / prediction_completed_at / prediction_cutoff / prediction_distribution_json / prediction_input_snapshot_id / feature_snapshot_id
- 真实标签：label_date / label_target_date / label_available_at / label_observed_at / label_maturity_status / actual_data_snapshot_id / actual_data_content_hash / actual_provider / actual_vendor_evidence_id / actual_local_capture_evidence_id / actual_ohlc_json / actual_path_metrics_json
- 指标：high/low/close_mae、high/low/close_pinball_json、coverage_50/coverage_80、interval_width_80、path_mae、path_mfe、path_min_return、path_max_return、endpoint_return、reference_return、executable_return
- 证据/状态：pit_status / oos_status / label_status / evaluation_status / eligibility_status / eligibility_reasons_json / validation_evidence_json / calculation_version / evaluator_version / is_test_fixture / sample_date / created_at
- 约束：`UNIQUE(prediction_event_id, label_id, evaluator_version)`——同版本幂等，不同 evaluator_version 保留独立历史。

## 4. 准入条件（validator，全部服务器端重读）
1. 预测事件真实存在、`prediction_status` 有效、含服务器端预测分布、`prediction_cutoff`、data/feature 快照 id；
2. Symbol / Horizon 事件与标签一致（不一致 → REJECTED）；
3. **Strict PIT 重算**：`classify_evidence_mode` 必须为 `STRICT_PIT`（DB vendor vintage 证据链完整）；`LIVE_OBSERVED`（仅 local_capture）与 `NONE` → BLOCKED（local_capture 永不升级 strict）；
4. 模型 OOS：artifact_purpose 必须 production（fixture/backtest → BLOCKED）；有训练过程者须 training_cutoff、training_dataset_fingerprint，且 `training_cutoff < prediction_cutoff`（否则 REJECTED）；统计基准须 algorithm_version；Ensemble 须可追溯 components + weights；
5. 标签：`label_status=mature`、symbol/anchor/horizon/target_date 完整、calculation_version、实际行情来源+内容指纹（vendor_evidence_id/data_vintage_id）；`label_available_at` 必须来自 `vendor_published_at`/`local_capture_observed` 显式证据，缺失或名义时间 → BLOCKED；
6. 时间序：`prediction_cutoff < label_available_at`（否则 REJECTED）。任一关键时间不可验证 → BLOCKED。

## 5. 评估指标（evaluation_service，仅 ELIGIBLE 计算）
- MAE：|P50 − actual|（high/low/close）
- Pinball Loss：P10/25/50/75/90
- 覆盖率：80%（P10–P90）、50%（P25–P75）；80% 区间平均宽度
- **路径 MAE/MFE** 来自标签 `path_min_return_from_entry` / `path_max_return_from_entry`——**绝不用终点收益替代**；`endpoint_return`（目标收益）、`reference_return`（anchor 收盘）、`executable_return`（next_open）严格分开。

## 6. 聚合（aggregation_service）
- 只聚合 `eligibility_status=ELIGIBLE`；默认排除 `is_test_fixture`（夹具不入正式统计）。
- 按 symbol / horizon / model_name / model_version / feature_version / calibration_version 严格分组。
- 返回 sample_count、sample_period、evaluation_ids、model_versions、feature_versions；样本 < min_samples → INSUFFICIENT；无样本 → BLOCKED。
- `overview()`：OOS_SAMPLE_COUNT / ELIGIBLE_SAMPLE_COUNT / BLOCKED_SAMPLE_COUNT / REJECTED_SAMPLE_COUNT / OOS_STATUS / 按周期·模型·版本分布 / 主要阻断原因 / 最近评估时间。

## 7. 与正式决策引擎连接（Task 5）
- `decision_service._load_mae_mfe_provenance_from_oos(symbol, horizon)` 取代旧的成熟标签路径：仅从 OOS 聚合（ELIGIBLE 真实样本）取 `expected_mae/mfe`，并携带 `oos_evaluation_ids / model_versions / feature_versions / oos_status=valid / pit_qualification=strict_pit / calculation_version`。
- 无足够真实 OOS 样本 → 返回 `{}` → `risk_analyzer` 判 `mae_evidence_missing` → 正式决策 `INSUFFICIENT_EVIDENCE`。**未放宽 risk_analyzer 门禁，未把 source 改成 oos 冒充。**

## 8. 迁移
- 表在 `PREDICTION_DB_PATH`（默认 `data/prediction.db`）中通过 `repository.init_oos_tables()` **幂等**创建：`CREATE TABLE IF NOT EXISTS` + `ALTER TABLE ADD COLUMN`（旧库补列）+ 唯一索引；不触碰任何旧表，不丢数据。
- 测试全部使用隔离临时 SQLite（`monkeypatch PREDICTION_DB_PATH`），不污染真实库。

## 9. 交付状态（诚实）
- 真实 OOS 样本：**0**（无供应商发布时间源 / 无历史实时预测-标签配对，离线）。
- ELIGIBLE：**0**；OOS_STATUS：**BLOCKED**（正确）。
- 合成/夹具仅用于验证门禁逻辑（`is_test_fixture=1`，被正式统计排除），**不代表真实市场验证**。

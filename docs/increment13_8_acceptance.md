# 增量13.8 验收报告 · P0-01 审计语义修复 + P0-02 真实 OOS Evaluation 证据体系

> 基线：PR #2 分支 `increment13.6-p0-05-p0-02`，起点 HEAD `c3efed4`（13.7 P0-01 修复）。

## 1. 交付概览
- **P0-01 审计语义修正（A/B/C）**：完成。
- **P0-02 独立 OOS Evaluation 证据体系（Task 1–6）**：完成（无真实数据时 fail-closed）。
- 真实 OOS 样本：**0**；ELIGIBLE：**0**；OOS_STATUS：**BLOCKED**（正确交付）。

## 2. 新增/修改文件
新增（`app/prediction/oos_evaluation/`）：
- `schemas.py`、`repository.py`、`validator.py`、`evaluation_service.py`、`aggregation_service.py`、`api.py`、`__init__.py`

修改：
- `app/prediction/backtest/walk_forward.py`：P0-01-A 三阶段时间语义（prediction_time/prediction_cutoff/execution_date/label_date/label_available_at/label_observed_at），`label_available_at` 无证据置 null+UNKNOWN，不再等于执行日；P0-01-B 拆分未来数据用途审计字段（去掉含糊的 future_rows_read）。
- `app/prediction/backtest/compare.py`：P0-01-C 训练截止追溯改为 `_pstr`（预测时点，不是 `_dstr`），补 training_cutoff/training_sample_max_date/fingerprint/artifact_purpose 等；P0-01-B 审计字段拆分。
- `app/prediction/decision/decision_service.py`：Task 5，新增 `_load_mae_mfe_provenance_from_oos`，正式 MAE/MFE 只来自 OOS 聚合；无 ELIGIBLE 样本→{}→INSUFFICIENT。
- `app/prediction/api.py`：挂载 OOS 只读路由（try/except 防御）。

测试：
- `tests/test_increment13_8_oos_evaluation.py`（18 场景，含空库/成熟标签不自动 OOS/strict/local_capture/时间序/训练截止/fixture/跨周期·模型·版本/幂等/版本独立/迁移/样本不足/夹具隔离）
- `tests/test_increment13_8_p0_01_audit.py`（P0-01-D 的 8 项审计回归）

文档：`docs/oos_evaluation.md`、本文件。

## 3. 数据库迁移
- `oos_evaluations` 表在 `PREDICTION_DB_PATH`（默认 `data/prediction.db`）中通过 `repository.init_oos_tables()` **幂等**创建：`CREATE TABLE IF NOT EXISTS` + `ALTER TABLE ADD COLUMN`（旧库补列）+ 唯一索引 `(prediction_event_id,label_id,evaluator_version)`。
- 不触碰任何现有表，不覆盖历史；测试全部使用隔离临时 SQLite，不污染真实库。

## 4. 测试结果
- 新增测试：30 项全 PASS（18 OOS + 8 audit + 相关）。
- 全量回归：`PREDICTION_ENABLED=1 pytest tests/ -q` → **689 passed, 1 warning**（0 failed）。
- `python -m compileall app` → OK。
- 注：单测通过 ≠ 真实市场验证；合成夹具仅验证门禁逻辑（`is_test_fixture=1`，排除出正式统计）。

## 5. 真实数据阻断原因（诚实）
- 本机无「供应商发布时间（vendor vintage）」源、无「历史实时预测-标签配对」样本、无券商真实成本配置；
- 故真实 OOS 样本 = 0，`eligibility_status` 全 BLOCKED，`OOS_STATUS=BLOCKED`；
- 未用 synthetic / historical_backfill / 成熟标签冒充 OOS；未放宽 Strict PIT/OOS 门禁。

## 6. 约束遵守
- 未修改 main；未合并 PR #2；未 force push；未改写历史提交；继续使用当前开发分支。

## 7. 仍未解决
- 真实 vendor 发布时间采集通道、真实历史实时预测库、券商成本配置存储 → 需真实数据接入后，OOS 才有 ELIGIBLE 样本，才能支撑买入价求解的真实证据。

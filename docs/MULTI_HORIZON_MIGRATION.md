# MULTI_HORIZON_MIGRATION · 数据库迁移说明

## 1. 原则

- 复用现有 `data/prediction.db`（`config.PREDICTION_DB_PATH`），**不删除、不重建**旧表。
- 采用**增量建表**：`CREATE TABLE IF NOT EXISTS` + `CREATE INDEX IF NOT EXISTS`，对已存在的库幂等。
- 迁移在首次使用多周期功能时惰性触发（`mh_repository.init_mh_tables()` 由 `_ensure()` 调用）；不改变主系统/既有预测行为。
- 任一迁移失败只影响多周期表创建，不触碰 `predictions/tasks/backtests/actuals/calibration` 旧表。

## 2. 新增表

| 表 | 作用 | 关键约束 |
|---|---|---|
| `mh_runs` | 多周期任务 | `run_key` UNIQUE（同请求幂等复用） |
| `mh_predictions` | 每 (symbol,base_date,horizon,mode) 快照 | `UNIQUE(symbol,base_date,horizon,prediction_mode)`；`INSERT OR IGNORE` 保证历史快照不可覆盖 |
| `mh_outcomes` | 实际兑现 | `prediction_id` 主键，`INSERT OR IGNORE` 幂等 |
| `mh_training` | 每周期训练记录（预留） | `PK(horizon,model_name,model_version,training_cutoff_date)` |

索引：`idx_mh_pred_sym(symbol,base_date)`、`idx_mh_pred_hz(horizon)`、`idx_mh_pred_created(created)`、`idx_mh_out_status(outcome_status,horizon)`。

## 3. 升级步骤

1. `.env` 设 `PREDICTION_ENABLED=1` 后重启服务。
2. 首次访问多周期接口（或运行一次多周期预测）即自动建表；无需手工脚本。
3. 旧库（含既有 `predictions/...` 表）不受影响，`init_db()` 与 `init_mh_tables()` 并存、互不干扰。

## 4. 回滚 / 兼容

- 回滚：删除 `mh_*` 四张表即可，不影响既有预测数据；或将 `PREDICTION_ENABLED=0` 关闭整个预测模块（不挂载路由）。
- 兼容：既有 `/api/prediction/*`（T+1）行为不变；`/history` 无多周期参数时维持旧返回。
- 已知：若曾用旧版 schema（`UNIQUE(run_id,symbol,horizon)`）建过 `mh_predictions`，因 `CREATE TABLE IF NOT EXISTS` 不会自动改约束——需在测试/升级时删除旧 `mh_predictions` 表重建（`data/prediction.db` 中 `mh_*` 为新增表，通常本任务首次引入，无此历史问题）。

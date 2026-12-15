# 数据库与 API 设计（DATABASE_AND_API_DESIGN）

> 规划文档。审计基准 SHA `0dc3ff21cf55e49d40294fc20b11d0875c41c5d3`。先审计现有库，再提出**增量、可回滚、兼容旧数据**的实体与 API 设计。**不破坏旧表、不重复存储。**

---

## 1. 现有数据库审计（真实 Schema）

**库 `data/prediction.db`**（`repository.py`）：

| 表 | 关键列 | 说明 |
|---|---|---|
| `predictions` | `id(pk), code, asof, model, created, payload(JSON)` | T+1 单模型预测快照（payload 存全量结果） |
| `tasks` | `id(pk), type, status, created, updated, error, result(JSON), progress(JSON)` | 后台任务/进度 |
| `backtests` | `id(pk), code, created, status, params, metrics, error` | walk-forward 回测结果 |
| `actuals` | `code, asof, prediction_id, actual_date, actual, pred_close_p50, close_abs_err, close_in_80, interval_type, created, updated; PK(code,asof)` | 兑现回填（幂等） |
| `calibration` | `code, target, level, qhat, n_calib, updated, calibration_asof, window_start, window_end, data_source, adjust, model_version, feature_version; PK(code,target,level)` | 共形校准参数 |

**多周期表**（`mh_repository.py`）：

| 表 | 关键列 | 约束/索引 |
|---|---|---|
| `mh_runs` | `run_id(pk), run_key(unique), base_date, prediction_mode, horizons, symbols, status, is_strict_backtest, data_cutoff, started_at, completed_at, error_message` | `UNIQUE(run_key)` 幂等 |
| `mh_predictions` | `prediction_id(pk), run_id, symbol, name, base_date, horizon, trading_days, target_date, model_name, model_version, data_fingerprint, expected_return, predicted_target_price, ret_lower/upper, price_lower/upper, prob_up/down/flat, confidence_score, expected_mfe/mae, risk_reward_ratio, model_status, calibration_status, calibration_applied, is_strict_backtest, prediction_mode, data_vintage_status, training_cutoff_date, payload(JSON), created` | `UNIQUE(symbol,base_date,horizon,prediction_mode,data_fingerprint)`；索引 `(symbol,base_date)`,`(horizon)`,`(created)` |
| `mh_outcomes` | `prediction_id(pk), run_id, symbol, horizon, base_date, target_date, actual_target_date, actual_close, actual_return, pred_return, pred_error, direction_correct, actual_mfe, actual_mae, outcome_status, data_source, settled_at, prediction_mode, is_strict_backtest, model_name, model_version, prob_up/down/flat` | 幂等 upsert（终态不覆盖） |
| `mh_training` | `horizon, model_name, model_version, training_cutoff_date, sample_count, feature_version, label_version, model_status, error_message, validation_metrics(JSON), created; PK(horizon,model_name,model_version,training_cutoff_date)` | — |

**结论**：现有库已覆盖「预测快照/兑现/任务/校准/多周期」，但**缺**：特征快照、模型注册/训练运行、统一分布、模型验证、诊断缓存、买入决策、策略回测。

---

## 2. 新增实体（增量迁移，不改旧表）

> 命名遵循「snake_case + 明确前缀」，全部含 `created REAL`。迁移只做 `CREATE TABLE IF NOT EXISTS` 与 `ALTER TABLE ADD COLUMN`（幂等、可回滚：旧代码忽略新表即回退）。

### 2.1 `feature_snapshots`（Layer1 PIT 证据链）
```sql
CREATE TABLE IF NOT EXISTS feature_snapshots(
  snapshot_id TEXT PRIMARY KEY,
  symbol TEXT, base_date TEXT, feature_version TEXT,
  features_json TEXT,               -- {feature: value}
  availability_json TEXT,           -- {feature: available_at}
  source TEXT, adjust TEXT, data_asof TEXT, data_snapshot_id TEXT,
  created REAL);
CREATE INDEX IF NOT EXISTS idx_fs_sym_date ON feature_snapshots(symbol, base_date);
```

### 2.2 `model_registry`（Layer2 模型注册）
```sql
CREATE TABLE IF NOT EXISTS model_registry(
  model_id TEXT,                    -- ridge/lightgbm/xgboost/arima/garch/egarch/hmm/ensemble/baseline
  model_version TEXT, horizon TEXT,
  model_kind TEXT,                  -- return/volatility/regime/ensemble/baseline
  params_json TEXT, feature_version TEXT, label_version TEXT,
  is_active INTEGER DEFAULT 1, created REAL,
  PRIMARY KEY(model_id, model_version, horizon));
```

### 2.3 `model_training_runs`
```sql
CREATE TABLE IF NOT EXISTS model_training_runs(
  run_id TEXT PRIMARY KEY, model_id TEXT, model_version TEXT, horizon TEXT,
  training_start TEXT, training_end TEXT, training_sample_count INTEGER, feature_count INTEGER,
  training_timestamp REAL, data_snapshot_id TEXT, feature_version TEXT,
  model_parameters TEXT, artifact_path TEXT, model_status TEXT, error_message TEXT);
CREATE INDEX IF NOT EXISTS idx_mtr ON model_training_runs(model_id, horizon, model_version);
```

### 2.4 `prediction_distributions`（Layer3 统一分布对象）
```sql
CREATE TABLE IF NOT EXISTS prediction_distributions(
  id TEXT PRIMARY KEY, run_id TEXT, symbol TEXT, base_date TEXT, horizon TEXT,
  model_id TEXT, model_version TEXT, data_snapshot_id TEXT,
  p10 REAL, p25 REAL, p50 REAL, p75 REAL, p90 REAL,
  expected_return REAL, return_basis TEXT,          -- 口径：close_to_close 等
  direction_prob REAL, direction_prob_calibrated INTEGER,   -- 是否校准
  interval_json TEXT, uncertainty REAL, extra_json TEXT,
  prediction_mode TEXT, created REAL,
  FOREIGN KEY(run_id) REFERENCES mh_runs(run_id));
CREATE INDEX IF NOT EXISTS idx_pd_key ON prediction_distributions(symbol, base_date, horizon);
```

### 2.5 `model_validation_results`（Layer5 OOS 指标）
```sql
CREATE TABLE IF NOT EXISTS model_validation_results(
  id TEXT PRIMARY KEY, model_id TEXT, model_version TEXT, horizon TEXT,
  validation_status TEXT,           -- passed/failed/insufficient
  metric_json TEXT,                 -- {mae,rmse,dir,ic,rank_ic,pinball,coverage,brier,...}
  oos_start TEXT, oos_end TEXT, sample_count INTEGER,
  purge_embargo TEXT, created REAL);
CREATE INDEX IF NOT EXISTS idx_mvr ON model_validation_results(model_id, horizon, model_version);
```

### 2.6 `model_diagnostics`（诊断缓存，键含 data_snapshot_id 保证可复现）
```sql
CREATE TABLE IF NOT EXISTS model_diagnostics(
  id TEXT PRIMARY KEY, chart_id TEXT, symbol TEXT, base_date TEXT, horizon TEXT,
  model_id TEXT, model_version TEXT, data_snapshot_id TEXT,
  payload TEXT, empty INTEGER, reason TEXT, created REAL,
  UNIQUE(chart_id, symbol, base_date, horizon, model_id, model_version, data_snapshot_id));
```

### 2.7 `buy_decision_snapshots`（Layer4）
```sql
CREATE TABLE IF NOT EXISTS buy_decision_snapshots(
  id TEXT PRIMARY KEY, symbol TEXT, base_date TEXT, horizon TEXT,
  decision_status TEXT,             -- ok / N/A
  buy_low REAL, buy_high REAL, buy_max REAL,
  target_conservative REAL, target_median REAL, target_optimistic REAL,
  expected_net_return REAL, target_prob REAL, target_prob_calibrated INTEGER,
  max_adverse REAL, stop_ref REAL, risk_reward_ratio REAL, model_agreement TEXT,
  cost_json TEXT, constraint_json TEXT, distribution_id TEXT,
  basis_json TEXT,                  -- 计算依据（P50/cost/r_min/ATR/dd_max/...）
  reason TEXT, prediction_mode TEXT, created REAL,
  UNIQUE(symbol, base_date, horizon, prediction_mode, distribution_id));
```

### 2.8 `strategy_backtest_runs` / `strategy_backtest_trades`（Layer5 策略）
```sql
CREATE TABLE IF NOT EXISTS strategy_backtest_runs(
  id TEXT PRIMARY KEY, strategy_id TEXT, symbol TEXT, horizon TEXT, params TEXT,
  gross_return REAL, net_return REAL, win_rate REAL, profit_factor REAL,
  max_drawdown REAL, sharpe REAL, turnover REAL, transaction_cost REAL,
  avg_holding REAL, mae REAL, mfe REAL, prediction_mode TEXT,
  oos_start TEXT, oos_end TEXT, created REAL);
CREATE TABLE IF NOT EXISTS strategy_backtest_trades(
  id TEXT PRIMARY KEY, run_id TEXT, symbol TEXT, entry_date TEXT, entry_price REAL,
  exit_date TEXT, exit_price REAL, holding_days INTEGER, gross_ret REAL, net_ret REAL,
  FOREIGN KEY(run_id) REFERENCES strategy_backtest_runs(id));
CREATE INDEX IF NOT EXISTS idx_sbt_run ON strategy_backtest_trades(run_id);
```

### 2.9 复用与不改动
- 复用 `mh_runs/mh_predictions/mh_outcomes` 作为「预测记录/兑现」主源；新表通过 `run_id`/`data_snapshot_id`/`distribution_id` 关联，**不重复存预测主体**。
- `feature_snapshots` 只存特征向量（大表按 symbol×base_date 分区/索引）；分布表只存分位与概率（不含原始样本）。

---

## 3. 主键/外键/索引/幂等 一致性规则

- 主键统一 TEXT（如 `pred-`/`fs-`/`dist-`/`mvr-`/`bds-`/`sbt-` 前缀 + uuid）。
- 外键：`prediction_distributions.run_id → mh_runs.run_id`；`strategy_backtest_trades.run_id → strategy_backtest_runs.id`；`buy_decision_snapshots.distribution_id → prediction_distributions.id`。
- 幂等：`feature_snapshots`(symbol,base_date,feature_version,data_snapshot_id) 唯一；`model_diagnostics` 复合唯一；`buy_decision_snapshots` 复合唯一；`mh_runs.run_key` 唯一（已有）。
- 索引：股票+日期、周期、模型+版本；分布/诊断/验证按 (symbol,base_date,horizon) 或 (model_id,horizon,model_version)。

## 4. 数据迁移策略（可回滚）

- 迁移脚本 `scripts/migrate_prediction_db_v2.py`：`CREATE TABLE IF NOT EXISTS` + `ALTER TABLE ADD COLUMN`（幂等）；不删列、不改旧列类型。
- 迁移前 `PRAGMA user_version` 记录版本；失败自动 `ROLLBACK`（DDL 在事务中执行；SQLite 支持事务内 DDL）。
- 回滚：旧代码只 SELECT 已知列，新表/新列不影响旧路径；提供 `--down` 仅删除本次新建的**空表**（有数据则拒绝，需手动确认）。
- 兼容：`mh_predictions.payload` 已含完整结果，可回填 `prediction_distributions` 作为历史重放基础。

---

## 5. API 设计（明确 Schema / 错误码 / 分页）

### 5.1 新增端点（挂在 `/api/prediction`）
| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/buy-decision` | 查询/计算买入决策（参数：symbol, base_date, horizon, r_min, fee_buy, fee_sell, stamp, slip, dd_max, mode） |
| GET | `/model-registry` | 模型×周期注册与验证状态矩阵 |
| GET | `/model-diagnostics` | 诊断图数据（symbol, base_date, horizon, model_id, chart_id） |
| POST | `/backtest/strategy` | 触发策略回测（含成本净收益），返回 task_id |
| GET | `/backtest/strategy/results` | 策略回测结果（分页） |
| GET | `/feature-snapshot` | 某 symbol+base_date 的特征快照与可用时间 |

### 5.2 统一响应封装与错误码
```json
{ "ok": true, "data": {...}, "meta": {"page":1,"page_size":50,"total":123} }
{ "ok": false, "error": {"code":"INSUFFICIENT_SAMPLES","message":"样本不足","detail":{...}} }
```
错误码：`BAD_REQUEST(400)`、`VALIDATION_FAILED(400)`、`NOT_FOUND(404)`、`INSUFFICIENT_SAMPLES(422)`、`MODEL_NOT_VALIDATED(422)`、`DATA_QUALITY_FAILED(422)`、`DECISION_NA(200, decision_status=N/A+reason)`、`QUEUE_FULL(429)`、`INTERNAL(500)`。

### 5.3 分页
- 列表接口统一 `page`(≥1) + `page_size`(1..200) + 返回 `total`；游标分页用于大表（diagnostics/trades）可用 `after_id`。

### 5.4 JSON Schema 示例（`GET /buy-decision` 响应 data 片段）
```json
{
  "symbol": "600519", "base_date": "2026-12-10", "horizon": "T+5",
  "decision_status": "ok",
  "current_price": 100.0, "price_asof": "2026-12-10",
  "buy_low": 91.0, "buy_high": 96.0, "buy_max": 102.6,
  "targets": {"conservative": 95.0, "median": 108.0, "optimistic": 118.0},
  "expected_net_return": 0.121, "target_prob": 0.58, "target_prob_calibrated": false,
  "max_adverse": -0.07, "stop_ref": 91.0, "risk_reward_ratio": 2.4,
  "model_agreement": "partial",
  "basis": {"P50":108.0,"c_buy":0.0008,"c_sell":0.0018,"r_min":0.05,"ATR":2.0,"dd_max":0.08,"distribution_id":"dist-..."},
  "provenance": {"source":"eastmoney_qfq","feature_version":"v2","data_snapshot_id":"fs-...","run_id":"mhrun-..."}
}
```
N/A 示例：`{"decision_status":"N/A","reason":"INSUFFICIENT_SAMPLES（T+20 样本 45 < 60）","targets":null,"buy_high":null}`。

## 6. 验收标准

- 迁移幂等、可回滚，旧表/旧 API 不受影响；`pytest` 通过。
- 新表主键/外键/索引齐全，历史预测可重放（由 `data_snapshot_id`+`payload` 还原）。
- 所有新 API 有封装/错误码/分页；`buy-decision` 在门禁不满足时返回 `decision_status=N/A` 而非伪值。
- 无重复存储（预测主体只在 mh_predictions；分布/决策/回测各司其职，用外键关联）。

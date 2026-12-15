# Phase 1 实施报告 — Feature Snapshots & Multi-Horizon Labels

> 仓库：`PengYanBen/quant`　基准提交（Phase 0 规划）：`3f9e960b526dd14333672018115b0d274b6472bd`
> 本轮：**Phase 1（实际代码开发）** — 特征快照 + 六周期标签 + 成熟度 + 严格 PIT 校验 + 迁移 + API + 测试，并修订 Phase 4 数学规格。
> 本文严格区分：已实现 / 部分实现 / 未实现 / 无法验证 / 已知限制。**不把设计当实现。**

---

## 0. 结论摘要

- 新增六周期标签引擎、特征快照、标签成熟度、严格 PIT 校验原语、独立存储层（4 张新表，增量幂等可回滚）、Phase1 API 路由，以及对 Phase 4 买入决策「净风险收益比/止损约束/买入区间」数学规格的修订与纯函数实现（数学层，非引擎）。
- 未改动 T+1 预测与既有 multi_horizon 业务逻辑；旧 API 兼容。
- 全量 `pytest`：**132 passed / 0 failed**（原 92 + 本轮 40）；`node --check` 通过；`prediction_selftest` 未回归。

## 1. 已实现（有真实代码 + 测试）

### 1.1 六周期标签系统 — `app/prediction/label_engine.py`
- 周期由唯一权威来源 `horizons.py`（`DEFAULT_HORIZONS`）提供，无重复硬编码。
- `compute_labels(symbol, df, anchor_dates, horizon_ids, today, ...)`：
  - `target_date = trading_calendar.next_trading_day(anchor, N)`（交易日历，非 DataFrame 行偏移）。
  - `return_h = target_price / anchor_price - 1`；`raw_return`/`adjusted_return` 均记录（qfq 口径下一致）。
  - 状态：`pending`(目标未到) / `mature`(目标到且目标日有有效收盘) / `unavailable`(目标到但无行情：停牌/缺失/未更新/退市) / `invalid`(anchor 非交易日/无 anchor 行情/日历覆盖不足)。
  - 每条标签含：`symbol, anchor_date, horizon, target_date, anchor_price, target_price, raw_return, adjusted_return, label_status, label_reason, label_available_at, trading_calendar_version, price_data_version, calculation_version`。
- 停牌**不会被误判为 0 收益**：目标日个股无 K 线（但日历为交易日）→ `unavailable`（`target_bar_missing_suspension`），不计入训练、不填未来价。

### 1.2 Feature Snapshot 系统 — `app/prediction/feature_snapshot.py`
- `build_snapshot(symbol, df, anchor_date, feature_version)`：基于 `feature_engineering.build_features` 计算 anchor 当日特征向量。
- 记录：`snapshot_id, symbol, anchor_date, feature_version, feature_schema_version, source_data_version, source_timestamp, available_at, feature_values(JSON), feature_quality(含逐特征 per_feature_available_at), missing_feature_count, computed_at, created`。
- `available_at = anchor_date`（价格/技术特征基于当日收盘，收盘后可用）；逐特征可用时间写入 `feature_quality.per_feature_available_at`，便于未来接入财务/新闻时给各自真实可用时间。
- 版本：`feature_version` 变更即生成**新快照**（稳定 snapshot_id 含版本），**不覆盖旧版本**（D9）。

### 1.3 标签成熟度管理（Task C）
- 逐标签独立 `label_status`；`select_training_labels` 仅取 `mature`；`maturity_by_horizon` 逐周期统计（T+1 mature 不代表 T+20 mature）。
- 成熟基于「target_date 是否已到（today）+ 目标日行情是否真实存在」，**不单纯用系统当前时间推断**；`unavailable` 不当作零收益；`invalid` 带原因。

### 1.4 严格 PIT 校验原语 — `app/prediction/pit_validation.py`
- `validate_feature_snapshot_pit`（D1：任一特征 available_at > cutoff → 拒绝）。
- `select_training_labels` / `validate_labels_trainable`（D2/D3：非 mature 不进训练）。
- `validate_feature_version_consistency`（D7）。
- `validate_data_version_evidence`（D6：无数据版本证据→证据不足）。
- `strict_pit_eligible(mode, snapshot, labels, cutoff, ...)`（D8：Current Model Replay 不得当作 Strict PIT；综合门禁）。

### 1.5 存储层 + 迁移 — `app/prediction/phase1_store.py`
- 4 张新表（增量、幂等 `CREATE TABLE IF NOT EXISTS` + 索引，复用 `PREDICTION_DB_PATH`）：
  - `feature_snapshots`（含唯一键 `symbol,anchor_date,feature_version,source_data_version`）
  - `multi_horizon_labels`（唯一键 `symbol,anchor_date,horizon,price_data_version,calculation_version` → D10 标签幂等）
  - `calendar_versions`、`data_snapshot_metadata`
- `migrate()`（幂等）；`rollback(confirm, only_if_empty)`（默认仅删空表，可回滚）；稳定主键 hash 保证幂等。

### 1.6 Phase 1 API — `app/prediction/phase1_api.py`（并入 `/api/prediction`）
- `POST /api/prediction/feature-snapshots`、`GET /api/prediction/feature-snapshots`、`GET /api/prediction/feature-snapshots/{snapshot_id}`
- `POST /api/prediction/labels/build`、`GET /api/prediction/labels`、`GET /api/prediction/labels/maturity`、`GET /api/prediction/labels/{symbol}/{anchor_date}`
- `GET /api/prediction/data-quality/snapshots`、`GET /api/prediction/pit/validation`
- 参数校验（Pydantic）、分页、幂等；错误码：400 输入 / 422 数据不可用 / 404 不存在 / 500 脱敏。

### 1.7 Phase 4 数学规格修订（数学层，非引擎）— `app/prediction/decision/formulas.py`
- §9.1 净风险收益比：改用「预期净盈利 / 预期净亏损」，含买入/卖出佣金、印花税、过户费、滑点、固定费用（`net_risk_reward` / `expected_net_profit` / `expected_net_loss`）。
- §9.2 止损：**用户最大亏损为硬上限**，不被波动率覆盖；引入「最小现实止损距离 `min_stop_dist`」；`feasible_stop` 在不可满足时返回 `feasible=False`；支持跳空 `gap_ratio`。
- §9.3 买入区间：`solve_buy_range` 由约束（净收益/最大亏损/净风险收益比/最小止损距离）求解，无解→不可行（N/A）。**未实现完整引擎**（不读库/不预测/不落快照）。

## 2. 部分实现 / 边界

- **PIT 证据范围**：价格/技术特征的 `available_at` 为 anchor 当日收盘；**财务/新闻特征未接入**，故严格 PIT 目前仅对「价格/技术」链路成立。
- **data_snapshot_metadata** 仅记录 source/adjust/data_asof；无供应商逐日修订历史。
- **API 前缀**在 `/api/prediction` 之下（复用现有认证/feature-gate），而非文档建议的 `/api/*` 顶层——按实际架构收敛，避免重复 API。

## 3. 未实现（明确不在本轮范围）

- 多周期训练型模型（Ridge/LightGBM/XGBoost/ARIMA 六周期训练）、Ensemble OOS 权重、模型注册/训练运行/验证表 → Phase 2。
- 完整买入决策引擎（读库/生成 `buy_decision_snapshots`/接口） → Phase 4。
- 模型诊断页/SHAP → Phase 3/7。
- 策略回测净收益/Sharpe/MDD/purge-embargo 全量 → Phase 5。

## 4. 无法验证（诚实标注）

- **真实历史供应商版本数据**：本环境无逐日修订/披露时间的历史版本源，严格 PIT 无法证明「事后修订数据在当时不可知」，故不宣称「完全历史可复现」。
- **像素级视觉验收**：本机 linux/arm64 无 Chromium；本轮无 Web 诊断页，无需视觉验收。

## 5. 已知限制

- `adjusted_return == raw_return`（行情取自前复权 qfq，未单独保存复权因子）；若未来接入未复权源需补因子换算。
- 停牌/退市判定基于「目标交易日个股是否有 K 线」的启发式（无权威逐日停复牌数据源）；已在 `label_reason` 区分 `suspension` 与 `data_not_updated_or_delisted`，但不宣称权威。
- `price_data_version` 由 `data_asof|source|adjust` 组成，是「可追溯标识」而非完整数据快照内容。

## 6. 新增数据库表与字段（本次迁移）

| 表 | 关键字段 | 唯一键/索引 |
|---|---|---|
| `feature_snapshots` | snapshot_id, symbol, anchor_date, feature_version, feature_schema_version, source_data_version, source_timestamp, available_at, feature_values(JSON), feature_quality(JSON), missing_feature_count, computed_at, created | UNIQUE(symbol,anchor_date,feature_version,source_data_version); idx(symbol,anchor_date) |
| `multi_horizon_labels` | label_id, symbol, anchor_date, horizon, target_date, anchor_price, target_price, raw_return, adjusted_return, label_status, label_reason, label_available_at, trading_calendar_version, price_data_version, calculation_version, created_at | UNIQUE(symbol,anchor_date,horizon,price_data_version,calculation_version); idx(symbol,anchor_date); idx(label_status,horizon) |
| `calendar_versions` | version, source, coverage_start, coverage_end, authoritative, created | PK(version) |
| `data_snapshot_metadata` | snapshot_id, symbol, source, adjust, data_asof, fingerprint, created | PK(snapshot_id) |

旧表（predictions/tasks/backtests/actuals/calibration/mh_*）**未改动**。

## 7. 测试数量与结果

- 本轮新增测试文件 6 个，**40 tests**：`test_phase1_labels.py`(11)、`test_phase1_feature_snapshot.py`(5)、`test_phase1_pit_validation.py`(7)、`test_phase1_migration.py`(4)、`test_phase1_api.py`(6)、`test_buy_decision_math.py`(7)。
- 全量 `pytest`：**132 passed / 0 failed**（无删除/弱化旧测试）。
- 覆盖的验收点（对应任务书 §十）：①六周期目标日 ②周末/节假日 ③停牌 ④连续停牌 ⑤缺失行情 ⑥复牌 ⑦上市不足 ⑧退市 ⑨复权一致性 ⑩available_at ⑪未来特征拦截(D1) ⑫标签成熟度(D2/D3) ⑬标签版本(calculation_version/幂等) ⑭快照幂等 ⑮标签幂等(D10) ⑯SQLite 事务 ⑰迁移回滚 ⑱旧 API 兼容 ⑲Replay 隔离(D8) ⑳Strict PIT 拒绝不合格样本。

## 8. 六周期标签实现说明（一句话）

每条标签都能解释：目标交易日（由交易日历 T+N 计算）、anchor/target 价格来源、状态（pending/mature/unavailable/invalid）与原因、成熟时间（目标日收盘后可用）、数据版本（price_data_version）与计算版本（calculation_version）——**停牌不会造成周期错位，也不会被当作零收益**。

## 9. Feature Snapshot 实现说明（一句话）

每次快照保留：特征名/值、计算版本与 schema 版本、原始数据版本、逐特征可用时间、缺失计数、计算时间；新版本特征生成新快照、旧快照不可变（D9）——**严格历史预测可追踪当时真正可用的特征**。

## 10. PIT 规则实现说明（一句话）

`available_at <= prediction_cutoff` 才能进 Strict PIT；未成熟标签不得训练；六周期独立成熟；数据/特征版本有证据才可信；Current Model Replay 不得冒充 Strict PIT——全部有可执行校验与测试（D1–D10）。

## 11. Phase 1 验收结果

- 六周期标签可计算且可解释（目标日/价格来源/成熟时间/数据版本）✅
- 特征快照可追踪当时可用特征（available_at + 版本 + 不可变）✅
- 严格 PIT 拒绝未来特征/未成熟标签/Replay 冒充 ✅
- 迁移幂等/可回滚/SQLite 事务 ✅；旧 API 兼容、旧表未动 ✅；全量 132 passed ✅
- 视觉验收：本机无 Chromium，本轮无 Web 诊断页，未做（如实标注）。

## 12. Phase 2 开始前的依赖与风险

- 依赖：本 Phase 的 `multi_horizon_labels`（六周期成熟标签 + price_data_version）作为 **Phase 2 多周期训练标签源**；`feature_snapshots` 作为训练特征源；`pit_validation` 作为训练集准入闸门。
- 风险：①多周期训练样本需严格只取 mature（否则泄漏）；②purge/embargo 尚未实现（Phase 5），跨周期重叠标签暂靠 mature 时间过滤，仍不足；③财务/新闻 PIT 未接入，特征来源须限定价格/技术；④数据版本证据为追溯标识，非内容级快照。

# Quant Phase 1 第二轮整改（Gate A–C）整改报告

## 1. 本轮基线 Commit

- 基线：`7b7826b23e18f6f15281b317248bba5f8453651c`（`main`，上一轮 P0/P1 整改结果）
- 分支：`main`；本轮在其上增量整改，未覆盖用户未提交修改（整改前工作区干净）。

## 2. 修改文件清单

**修改（app/）**
- `app/prediction/phase1_store.py`：Gate A 逐样本匹配查询（`list_all_feature_snapshots` / `find_feature_snapshots` / `list_all_data_snapshots` / `find_data_snapshot_by_content`）；Gate C 数据快照内容列与 `calendar_version_records` 不可变表、重建函数、幂等补列迁移。
- `app/prediction/phase1_training.py`：**P0-01 逐样本匹配 + 强制 PIT**（`build_training_samples_matched` / `build_training_dataset_from_store` 重写），保留标签级纯函数 `build_training_samples` 向后兼容。
- `app/prediction/data_versioning.py`：Gate C **完整 OHLCV 内容序列化**（`full_content_json`/`df_from_content_json`）、全精度 hash（repr，不用 round6）、`fetched_at` 未知置 None。
- `app/prediction/decision/formulas.py`：Gate B——订单级成本模型贯穿、`buy_low` 无依据返回 None、去伪造 P10、分位数顺序校验、model/assumption 区分、有界求解 + solve_trace。
- `app/prediction/pit_validation.py`：日历覆盖缺失（`calendar_coverage_missing`）纳入 PIT 校验。
- `app/prediction/trading_calendar.py`：日历内容 hash / `calendar_version_id` / `all_trading_days` / 真实 `fetched_at`（未知=None）。
- `app/prediction/phase1_api.py`：数据快照落库携带完整内容与来源/复权/版本字段。
- `tests/test_buy_decision_math.py`：按 Gate B 新语义更新 solve_buy_range / buy_low 相关用例（旧用例编码的是被推翻的旧行为）。

**新增**
- `tests/test_phase1_gate_a.py`（Gate A，12 用例）
- `tests/test_gate_b.py`（Gate B，21 用例）
- `tests/test_gate_c.py`（Gate C，14 用例）
- `tests/test_gate_migration.py`（数据库迁移，4 用例）
- `docs/stage2/quant_phase1_gate_abc_progress.md`（任务/风险/进度）
- `docs/stage2/quant_phase1_gate_abc_fix_report.md`（本报告）

## 3. P0/P1/P2 问题逐项整改情况

| 编号 | 问题 | 状态 |
|---|---|---|
| P0-01 | 训练样本错误复用最新特征快照、未传版本时绕过 PIT | **FIXED_AND_TESTED** |
| P1-01 | buy_low 用 P10 充当入场下界（语义错误） | **FIXED_AND_TESTED** |
| P1-02 | 订单级成本未贯穿全部链路 | **PARTIALLY_FIXED** |
| P1-03 | 缺 P10 时用 P50*0.9 伪造分位数 | **FIXED_AND_TESTED** |
| P2-01 | buy_high 固定 300 点网格 / `cap*0.5` 下界 | **PARTIALLY_FIXED** |
| P1-04 | 仅哈希不存内容，无法历史重建；fetched_at 用 asof 冒充 | **FIXED_AND_TESTED** |
| P1-05 | 日历版本无内容身份/可被 INSERT OR REPLACE 覆盖 | **FIXED_BUT_NOT_FULLY_VERIFIED** |

## 4. 每个问题的原始缺陷及修复方案

**P0-01（Gate A）** 缺陷：`build_training_dataset_from_store` 仅取一条最新快照校验多个历史 anchor；未传 `expected_feature_version` 时跳过特征 PIT。
修复：
- 每条标签按 `symbol + anchor_date + source_data_version(=label.price_data_version) + feature_version` **逐条匹配自己的特征快照**，并按 `symbol + content_hash 前缀` 匹配该样本的原始行情快照；**禁止**一条快照复用于多个 anchor。
- **强制 PIT**（即使未传 expected_feature_version）：feature_available_at≤cutoff、label_available_at≤cutoff、label 必须 mature、快照与标签 symbol/anchor/source_data_version 一致、日历权威覆盖、数据版本证据充分、特征字段存在。
- 默认版本选择：未指定 expected 时用当前注册版本；同 (symbol,anchor,data_version) 多版本无法消歧 → 拒绝（不猜）。
- 缺快照 / 数据版本不符 / 版本歧义 / 缺行情快照 → 排除样本并给**可追溯原因**。
- 每条样本返回 sample_id / feature_snapshot_id / label_id / source_data_snapshot_id / feature_version / label_version / source_data_version / pit_validation_status / validation_errors；数据集返回 total/eligible/excluded/按原因/按 horizon/按数据版本统计。

**P1-01（Gate B）** 缺陷：`buy_low = min(buy_high, P10)`，把终点分位数当入场下界。
修复：`buy_low` 仅当外部提供经验证 `entry_rule.entry_lower_bound` 时输出；否则 `buy_low=None` + `entry_range_status="insufficient_evidence"`。P10 只用于悲观情景，绝不当 buy_low/止损。

**P1-02（Gate B）** 缺陷：新增 TradingCostConfig 未贯穿所有计算链路。
修复：`solve_buy_range` 全流程改用**订单级成本**（`order_buy_cost`/`order_sell_proceeds`/`feasible_stop_order`/订单级净收益与净 RR），纳入最低佣金、买卖分方向滑点、卖出印花税、双边过户费、整手、tick、涨跌停。**说明**：旧的「比例成本」纯函数（buy_cost/net_return/feasible_stop/max_buy_for_min_net_return）予以保留，但经核查**仅被 formulas.py 内部/测试使用，不在任何生产决策路径**；为满足「不一部分新一部分旧」的严格口径，此项目前标记 **PARTIALLY_FIXED**（未删除 legacy 纯函数）。

**P1-03（Gate B）** 缺陷：`_scenarios` 用 `P10=P50*0.9` 伪造分位数。
修复：只用真实分位数；缺失→`None`+`missing_quantile`；校验 `P10≤P25≤P50≤P75≤P90`（违规置 `quantile_check.ordered=False`，不静默修正）；区分 `scenario_type="model_prediction"`（需完整 source_model/model_version/horizon/calibration_version/prediction_timestamp/prediction_status）与 `"assumption"`。

**P2-01（Gate B）** 缺陷：固定 300 点网格 + 无业务依据的 `cap*0.5` 下界。
修复：改为基于 `[跌停, min(现价, 涨停)]` 业务边界的**有界网格**（自适应 ≤4000 点）+ tick 对齐 + 整手 + 输出 `solve_trace`（cap/lower/tick/steps/evaluated/found）+ 无解原因。**说明**：尚非解析反解/二分精确求解，窄可行区间保证受网格分辨率限制 → 标记 **PARTIALLY_FIXED**。

**P1-04（Gate C）** 缺陷：只存 hash 不存内容，无法重建；hash 用 round(6) 可能掩盖修订；fetched_at 缺省用 data_asof 冒充。
修复：`data_snapshot_metadata` 增 `content_json`（完整 OHLCV）+ source_version/adjust_method/adjust_factor_version；hash 基于 **repr 全精度** + schema/复权规则版本入 hash；`fetched_at` 无真实抓取时间→None；提供 `reconstruct_snapshot_df` 历史重建。**重建测试**：重建 df→重算 hash 与原一致→重算特征与原快照特征一致。

**P1-05（Gate C）** 缺陷：日历版本无内容身份、`INSERT OR REPLACE` 可覆盖历史；PIT 未校验覆盖缺失。
修复：新增 `calendar_version_records`（PK=`calendar_version_id`=内容 hash，`INSERT OR IGNORE` 不覆盖）；`trading_calendar.calendar_info` 暴露 content_hash/calendar_version_id；提供 `reconstruct_calendar_days`；PIT 增加 `calendar_coverage_missing`。**保留**：`fetched_at` 目前为 None（真实抓取时间不可证），因此「预测时点可证该日历版本已可获得」这一子项**未完全实现** → 标记 **FIXED_BUT_NOT_FULLY_VERIFIED**。

## 5. 数据库结构变化及迁移方案

- `data_snapshot_metadata` 新增列：`content_json`、`source_version`、`adjust_method`、`adjust_factor_version`（旧列保留）。
- 新表 `calendar_version_records(calendar_version_id PK, version, source, source_version, coverage_start, coverage_end, authoritative, content_hash, days_json, fetched_at, created)`。
- 旧表 `calendar_versions` 保留，写入改为 `INSERT OR IGNORE`（不再 `INSERT OR REPLACE`，避免覆盖历史）。
- 迁移：`init_phase1_tables()` 内 `_ensure_columns()`（`PRAGMA table_info` 判定 + `ALTER TABLE ADD COLUMN`），**幂等**、不删历史行、旧行新列为 NULL（明确缺失）；`migrate()` 可重复执行。
- 迁移测试 `tests/test_gate_migration.py`：空库初始化、重复初始化幂等、旧库缺列升级补列（历史行保留、新列 NULL）、重复 migrate 幂等。

## 6. 新增 API 与字段说明

- `POST /api/prediction/training-samples`（P0-01 唯一训练入口）返回：
  - `samples[]`：`sample_id, symbol, anchor_date, horizon, prediction_cutoff, feature_snapshot_id, label_id, source_data_snapshot_id, feature_version, label_version, source_data_version, pit_validation_status, validation_errors`
  - `excluded_samples[]`：同上 + 排除原因
  - `summary`：`total / eligible / excluded / excluded_by_reason / by_horizon / by_data_version`
- 特征/数据快照落库新增：`content_json, source_version, adjust_method, adjust_factor_version`；`fetched_at` 未知为 null。
- 日历：`calendar_version_id`、`content_hash`、`reconstruct_calendar_days(calendar_version_id)`。

## 7. 新增测试清单

- `tests/test_phase1_gate_a.py`（12）：多 anchor 分别匹配、最新快照不能用于历史 anchor、缺某 anchor 只排除该样本、不传版本仍 PIT、source_data_version 不符拒绝、feature/label 晚于 cutoff 拒绝、同 anchor 多版本、六 horizon 分别构建、分页>200 不漏、顺序无关、重复一致。
- `tests/test_gate_b.py`（21）：最低佣金触发/不触发、买卖费用差异、印花税方向、滑点、整手、tick、涨跌停、capital/shares/estimate 模式、负数/NaN/Inf/零股校验、分位数顺序、缺失不伪造、scenario_type、buy_low null/entry_rule、solve_trace。
- `tests/test_gate_c.py`（14）：hash 内容敏感（OHLCV/成交量/复权规则版本/1e-9 全精度）、同内容同 hash、快照不可变可检索、历史行情重建（hash+特征一致）、fetched_at 未知 None、日历版本不可变/重建、PIT 覆盖缺失/版本缺失/fallback/越界拒绝。
- `tests/test_gate_migration.py`（4）：空库初始化、重复初始化、旧库升级补列、重复 migrate。
- `tests/test_buy_decision_math.py`（13，更新）：按新语义验证 solve/buy_low/scenarios/订单成本。

## 8. 完整测试执行命令

```bash
cd quant
python3 -m pytest tests/ -q
```

## 9. 测试真实执行结果

- `python3 -m pytest tests/ -q` → **199 passed**（约 10s）。
- 其中：原有回归用例全部保留并通过（未删除/弱化任何旧用例；仅 `test_buy_decision_math.py` 中 3 个编码了被 P1-01 推翻旧行为的用例按新规范更正）；新增 Gate A 12 + Gate B 21 + Gate C 14 + 迁移 4。

## 10. 尚未解决的问题

- **P1-02**：legacy 比例成本纯函数未删除（已确认不在生产决策路径，但严格「完全统一」口径下仍算部分）。
- **P2-01**：buy_high 求解为有界网格，非解析/二分精确；窄区间存在分辨率极限。
- **P1-05**：日历「预测时点可证版本已可获得（fetched_at≤cutoff）」未实现（fetched_at 目前 None）。
- 数据快照与标签的 linkage 依赖 `content_hash` 前缀匹配（同为同源 df 计算），跨数据源/重抓的边界情形需更多验证。

## 11. 已知风险

- 交易成本默认值为**估算假设**（非某券商真实费率），真实使用须按账户配置；小额订单最低佣金影响显著。
- `estimate_only` 模式结果为估算，不可标记为可执行方案。
- 行情/日历内容 hash 依赖数值序列化的确定性；不同平台浮点序列化极端情况需回归监控。
- 陈旧旧库升级后新列为 NULL，读取方需容忍缺失并回退到「不可证」语义（不得当默认值）。

## 12. Gate A 是否通过

**通过（PASS）。** P0-01 FIXED_AND_TESTED：逐样本匹配 + 强制 PIT + 可追溯 + 数据集汇总，12 场景测试全绿；每条样本可回答「用了哪条标签/哪条快照/哪份行情/预测时点/为何符合 PIT」。

## 13. Gate B 是否通过

**未完全通过（PARTIAL）。** P1-01、P1-03 FIXED_AND_TESTED；P1-02、P2-01 为 PARTIALLY_FIXED（决策主路径已统一订单级成本、buy_high 有界求解 + 约束/轨迹已实现且测试，但 legacy 纯函数未清除、求解非解析精确）。按 Gate B 完成标准（任一买入/止损/目标/收益金额均由统一成本模型复算）主路径已满足，但严格口径下仍有部分项。

## 14. Gate C 是否通过

**核心通过、可获得性子项部分（PASS核心 / 部分）。** P1-04 FIXED_AND_TESTED（存内容+全精度 hash+重建+fetched_at 诚实）；P1-05 版本身份/不可覆盖/重建/覆盖缺失 FIXED，但「可获得时点」未证（FIXED_BUT_NOT_FULLY_VERIFIED）。给定历史训练记录可恢复其行情内容、特征版本、标签版本、日历版本（含内容 hash），满足 Gate C 主目标。

## 15. 是否具备进入正式 Phase 2 训练的条件

**暂不具备（NOT READY）。** 需先：
1. 收尾 P1-02（清理 legacy 成本函数，全链单一成本模型）与 P2-01（解析/精确求解）；
2. 补齐 P1-05 的日历「可获得时点」证据（引入真实 fetched_at 并在 PIT 校验）；
3. 以统一 Training Dataset Builder 为 Phase 2 唯一入口，进一步验证跨数据源/重抓的版本一致性。
在此之前**不得输出具有误导性的 BUY 建议**。本轮完成不代表系统具备真实买卖建议能力；Phase 2 必须再经 Purged Walk-Forward / Embargo / 概率与分位数校准 / 真实成本 / OOS 收益与回撤 / MAE-MFE 等严格验证。

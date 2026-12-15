# Quant · 增量 5 整改报告（独立审查 P0 收口）

- 审查报告基线：`dd5420882ccf47b3975cc011bcfe55e6271584ff`（审查报告"当前最新提交"）+ `7a7c9dd`（"代码整改提交"）
- 本轮执行前 **main 实际 HEAD**：`472f42be0ac3c3e021482faf0e37654b9f3d26c1`（= devspace/main，已核实）
- 测试环境：Python 3.11.16 · pandas · numpy · pytest
- 全量测试（真实输出）：`python3 -m pytest tests/ -q` → **347 passed**

---

## 〇、基线与审查报告的差异核对（重要，先看这里）

审查报告以 `dd54208 / 7a7c9dd` 为基线；**但 `dd54208` 是当前 HEAD `472f42b` 的祖先（落后 7 个提交）**。在 `dd54208` 之后，已完成 **增量1/2/3/4A**（提交 `9f8c36e → e681856 → a235fb7 → 99eb87d → 472f42b`）。因此审查报告中的部分结论**已过时**：

| 审查条目 | 报告结论 | 实际当前（HEAD `472f42b`） |
|---|---|---|
| P0-01 GBDT 原始 DataFrame 训练旁路 | 存在旁路 | **已在增量4A 修复**：`gbdt.train_and_persist/fit_models` 拒绝 raw df、`_run` 冷缓存禁止 raw-df 训练、`service.train_models` 经严格矩阵+Gate；并有 `tests/test_training_chain_gate.py` 覆盖 |
| P1-04 标签分页无统一快照 | 使用 OFFSET/多次连接 | **已在增量2 修复**：`load_all_labels` 单一读事务 + Keyset Pagination |
| P0-02 多周期 Strict 仅历史截断 | 仅日期截断却称 strict | **本轮修复**（见 P0-02） |
| P0-03 买入决策 executable 证据不足 | 仅凭状态字符串/prev_close | **本轮修复**（见 P0-03） |
| P1-01/02/03/05/06/07、P2 | 未解决 | 多数仍未解决（如实保留，见 §六） |

> 说明：本节用于避免"对着旧基线重复返工"。P0-01 与 P1-04 不再重做，仅在 §三给出代码/测试证据。

## 一、修改文件清单（本轮）

| 文件 | 改动 |
|---|---|
| `app/prediction/decision/formulas.py` | P0-03：新增 `MarketRuleEvidence` / `TradingCostEvidence` 证据对象 + `market_rule_confirmed()` / `cost_evidence_confirmed()`；`solve_buy_range` 增加 `market_rule_evidence`/`cost_evidence` 入参；`price_limit_confirmed` 现需真实市场规则证据；`executable` 现需真实市场+成本证据 + 已建立买入下界（buy_low 非 None）+ 复算通过；返回新增 `market_rule_confirmed/cost_evidence_confirmed/decision_ready/executable_reasons` |
| `app/prediction/multi_horizon.py` | P0-02：新增 `_strict_vintage_evidence(dq)`；`is_strict_backtest` 现需真实 vintage 证据（快照ID/内容Hash/fetched_at/复权因子版本/日历版本）；`MODE_B` 结果新增 `strict_status`（ok/blocked）与 `strict_blocked_reasons` |
| `tests/test_fifth_review.py` | 新增 4 条 P0-03 反例测试 |
| `tests/test_fourth_review.py` | `test_P0_03_verified_cost_executable` 适配（提供真实证据 + 已建立下界，仍断言 executable=True） |
| `tests/test_third_review_cost.py` | `test_estimate_only_vs_executable` 适配（同上，收紧而非弱化） |
| `tests/test_multi_horizon.py` | `test_mode_b_fewer_and_strict` 适配 P0-02（MODE_B 现如实 `is_strict_backtest=False/strict_status=blocked`，仍断言 model_status=ok） |

## 二、测试执行结果（真实输出）

```
$ python3 -m pytest tests/ -q
347 passed
```
- 本轮新增 P0-03 反例 4 条（fifth_review）；适配既有测试 3 处（fourth_review / third_review_cost / multi_horizon），**均为"补齐证据/纠正错误 strict 声明"，未删除、未跳过、未弱化断言**。
- 既有 Gate A/B/C、第三/四/五轮（增量1-4A）回归全绿。

## 三、P0-01（GBDT 原始 DataFrame 旁路）—— FIXED_AND_TESTED（增量4A 完成，本轮复核）

- **原始根因**：`service.train_models → gbdt.train_and_persist(df) → _fit(df) → _xy(df)` 用原始行情自建特征/标签训练，绕过 PIT 门禁。
- **代码证据**（当前 HEAD 已存在）：
  - `app/prediction/models/machine_learning/gbdt.py`：`train_and_persist` / `fit_models` 对 `isinstance(obj, pandas.DataFrame)` 直接抛 `StrictPITGateError`；`_run` 冷缓存分支返回 `available=False`（禁止 raw-df 训练）。
  - `app/prediction/strict_training_matrix.py`：从 Phase1 持久化快照构建 X/y 并过 Gate（`assert_training_matrix`）。
  - `app/prediction/service.py`：`train_models` 经 `build_strict_training_matrix` + Gate，缺失 `training_cutoff`/空数据 → fail-closed。
- **测试证据**：`tests/test_training_chain_gate.py`（`train_and_persist(raw_df)`/`fit_models(raw_df)` 抛错；`run_lightgbm/run_xgboost(raw_df)` 不可用；`service.train_models` fail-closed）、`tests/test_strict_training_matrix.py`。
- **状态**：**FIXED_AND_TESTED**（对"消除 raw df 训练旁路"）。残留：`compare.py`/`runner` 未显式加 Gate 断言（依赖 fit_models 守卫 → 现为 fail-closed，非"每 fold 用严格数据集"），标 **PARTIAL**。

## 四、P0-02（多周期 Strict 仅历史截断）—— FIXED_AND_TESTED

- **原始根因**：`run_multi_horizon/MODE_B` 仅按 `base_index` 截断历史，`is_strict_backtest` 由 `validate_pit_eligibility`（qfq/权威日历/覆盖/样本数）决定——**无法证明基准日当时真实可获得行情**（可能是事后下载的、含后续复权修订的前复权数据）。
- **修改**：新增 `_strict_vintage_evidence(dq)`：要求 `data_snapshot_id/content_hash/fetched_at/adjust_factor_version/calendar_version_id` 等真实不可变快照证据；`data_adapter.load_history` 仅返回当前 qfq 行情、不含不可变历史快照 → **一律 blocked**。`compute_horizon_prediction` 成功/不足分支均输出 `is_strict_backtest=bool(elig_ok and vintage_ok)`、`strict_status`（ok/blocked）、`strict_blocked_reasons`；缺证据时 `reason=historical_vintage_evidence_missing`。
- **修改前**：MODE_B `is_strict_backtest=True`（不实）。**修改后**：MODE_B 如实 `is_strict_backtest=False / strict_status="blocked" / strict_blocked_reasons 含 historical_vintage_evidence_missing`（预测数值仍以"历史截断模拟"给出，但不再宣称 strict）。
- **测试证据**：`tests/test_multi_horizon.py::test_mode_b_fewer_and_strict`（断言 blocked + reason；`model_status` 仍 ok）。
- **状态**：**FIXED_AND_TESTED**（就"不再把历史截断模拟标为 strict"而言）。真正可宣称 strict 需要接入真实供应商 Vintage 数据源 → 该能力当前 **unsupported/blocked**（如实，不伪造）。

## 五、P0-03（买入决策 executable 证据不足）—— FIXED_AND_TESTED

- **原始根因**：`price_limit_confirmed = (ref_src == "prev_close")`；`executable` 仅凭 `cost_status` 字符串 + `prev_close` + `verified`；`entry_rule` 缺失时 `buy_low=None` 但 `executable` 仍可能 True；`broker_verified` 只是状态字符串，不等于真实券商/市场规则证据。
- **修改**：
  - 新增 `MarketRuleEvidence`（交易所/板块/证券类型/ST/上市日/涨跌停规则版本/生效日/来源）与 `TradingCostEvidence`（券商或账户来源/佣金率/最低佣金/印花税/过户费/买卖滑点/配置版本/有效日期/确认状态）。
  - `price_limit_confirmed` 现需 `prev_close` **且** 市场规则证据齐全；`executable` 需真实市场证据 + 真实成本证据（confirmed_status∈{broker_verified,user_confirmed} 且费率/版本齐全）+ 已建立买入下界（`buy_low` 非 None）+ 独立复算通过。
  - 缺少下界时仍返回最高可接受买入价（`feasible=True, buy_high` 有值），但 `executable=False, decision_ready=False`；返回 `executable_reasons` 解释原因。
- **测试证据**：`tests/test_fifth_review.py`（4 条）：仅状态字符串+prev_close（无证据）→ executable False（含 market/cost evidence missing 原因）；全证据 → executable True/decision_ready True；缺下界 → feasible True 但 executable False（reason=entry_lower_bound_not_established）；成本证据未确认 → executable False。
- **状态**：**FIXED_AND_TESTED**（就"executable 需真实市场+成本证据、缺下界不可执行"而言）。**注意**：证据对象仍由调用方提供，系统不校验其"真实性"（无真实券商/交易所适配器）→ 属"证据结构齐全"，非"券商真实下单已验证"。真实下单能力仍应视为未验证。

## 六、P1 / P2 状态（如实，未在本轮解决 → 保留 NOT PASS）

| 条目 | 状态 | 说明 |
|---|---|---|
| P1-01 Calendar Hash 调用方可控（save_calendar_version 信任入参 hash/id） | **NOT_FIXED** | 读取期已严格（增量2/3），写入期 canonical 重算未做 |
| P1-02 validate_calendar_authority 无证据时兼容放行 | **PARTIAL** | strict 路径（require_full_content_identity）已 fail-closed；旧兼容分支仍在 |
| P1-03 行情 PIT 缺 data_asof/vendor 真实性 | **PARTIAL** | 增量2 有 fetched_at/vendor fail-closed；data_asof<=cutoff、真实 vendor adapter 未做 |
| P1-04 标签分页统一快照 | **FIXED_AND_TESTED（增量2）** | 单事务+Keyset；10000+多连接并发压测未补 |
| P1-05 Conformal Purge/Embargo | **NOT_FIXED** | 未做 |
| P1-06 Actuals T+1 按交易日历兑现 | **NOT_FIXED** | 未做 |
| P1-07 训练/预测职责混合 | **PARTIAL** | 增量4A 已使预测冷缓存不训练；显式 registry 未建 |
| P2-01..04 | **NOT_FIXED** | 未做 |

## 七、GitHub Actions

**未在本沙箱运行/不可观测**，不提供虚假 CI 链接与 Job 状态。唯一真实测试证据为本地 `347 passed`。

## 八、是否允许进入 Phase 2 / 结论

- 三个 P0（就"封堵训练旁路 / 不再把历史截断标为 strict / executable 需真实证据"三点的**代码与测试层面**）：P0-01 已修复（4A）、P0-02 本轮修复、P0-03 本轮修复。
- **但整体 `STRICT_PIT_GATE` 仍 ≠ 全局 PASS**：
  - P0-02 的"真正 strict"需真实供应商 Vintage 数据源 → 当前 **unsupported/blocked**；
  - P0-03 证据对象仍无真实券商/交易所校验（真实可下单未验证）；
  - P1-01/P1-05/P1-06/P2 未解决；CI 未验证。
- **不建议进入 Phase 2**；不得宣称"Strict PIT 全链路 PASS"，不得把 MODE_B 结果当作已证明无未来泄漏的正式 OOS，不得把 `executable=True` 等同于券商真实可下单。

## 九、状态总表

| 问题 | 状态 | 代码证据 | 测试证据 |
|---|---|---|---|
| P0-01 训练旁路 | FIXED_AND_TESTED（4A） / compare·runner PARTIAL | gbdt.py 守卫、strict_training_matrix.py、service.py | test_training_chain_gate、test_strict_training_matrix |
| P0-02 多周期 strict 不实 | FIXED_AND_TESTED（真实 vintage 能力 unsupported/blocked） | multi_horizon.py `_strict_vintage_evidence` | test_multi_horizon `test_mode_b_fewer_and_strict` |
| P0-03 executable 证据不足 | FIXED_AND_TESTED（证据结构齐全；真实下单未验证） | formulas.py 证据对象+门禁 | test_fifth_review（4 条）、fourth_review/third_review_cost 适配 |
| P1-01/05/06、P2 | NOT_FIXED | — | — |

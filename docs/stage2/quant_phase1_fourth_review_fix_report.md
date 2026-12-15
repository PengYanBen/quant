# Quant · Phase 1 第四轮整改 — 修复与核验报告

- 报告日期：2026-12-16
- 规格指定基线 Commit：`4407d813c87cf6001a5f0a8004fffa828c15c873`（第三轮定向整改）
- 核验时仓库 HEAD：`7a7c9dd539ed1a5415f2a004e33485fd22a1902e`（`v_1216`，为基线 `4407d813` 的**直接子提交**）
- 测试环境：Python 3.11.16（linux / arm64）· pandas · numpy · pytest · fastapi · TA-Lib

---

## 0. 核验结论与诚实声明（重要）

本轮任务为"在基线 `4407d813` 上实施第四轮整改"。核验时发现：仓库 `main` 当前提交 `7a7c9dd` **已经包含完整的第四轮整改实现**。

- `git diff 4407d813..7a7c9dd`：10 个文件、`831 insertions(+), 183 deletions(-)`，改动范围恰好覆盖 P0-01 / P0-02 / P0-03 / P1-01 / P1-02 的全部要求；
- 新增 `tests/test_fourth_review.py`（29 条用例；该文件在基线中不存在）；
- 新增 `docs/stage2/quant_phase1_fourth_review_progress.md`（计划与风险记录；基线中不存在）；
- 对既有测试 `tests/test_gate_b.py` / `tests/test_phase1_gate_a.py` / `tests/test_third_review_cost.py` 做了**收紧**（非弱化，见 §1）。

因此，**代码层面的第四轮整改在仓库中已存在**。本报告的定位是：对这些已存在实现做独立的**逐项核验 + 全量测试执行 + 断言完整性审查**，并补齐规格要求但仓库缺失的**最终报告文件**（即本文件）。

> 诚实边界：下文"修改文件 / 修复方案"栏描述的是仓库在 `7a7c9dd` 中**已有**的改动（作为对照规格逐项核验的依据），**并非本轮由本人从零重新编写**。本轮实际新增产物为：本报告文件、进度文件的状态更新，以及对全量测试与断言完整性的独立复核记录。

---

## 1. 全量测试与断言完整性

| 命令 | 结果 |
|---|---|
| `python3 -m pytest tests/ -q` | **268 passed**, 1 warning（`StarletteDeprecationWarning`，非失败） |
| `python3 -m pytest tests/test_fourth_review.py -q` | **29 passed** |

**断言完整性审查（逐行比对 `7a7c9dd` 对既有测试的改动）——均为收紧，无删除/弱化：**

- `tests/test_gate_b.py`：`test_solve_executable_by_shares_rounds_lot` → 改为 `test_solve_shares_must_be_whole_lot`。由"250 静默取整为 200"改为"默认拒绝（`feasible is False`, `order_size_status == invalid_size`），仅 `allow_lot_rounding=True` 才取整到 200"。
- `tests/test_phase1_gate_a.py`：`_build` 显式 `source_data_check=False`（纯匹配测试不校验原始行情 PIT，由专门 P0-01 测试覆盖）；`test_case10` 增加真实行情快照（含 `fetched_at` / `content_json` / `adjust_factor_version`）、label 绑定 `calendar_version_id`、并新增 `assert res["dataset_complete"] is True`。
- `tests/test_third_review_cost.py`：`test_estimate_only_vs_executable` 中，`capital=100000` 的默认成本结果由 `executable is True` 改为 **`is False`** 且 `cost_status == "estimated_default"`；仅当 `cost_status="broker_verified"` 且提供前收/板块时才 `executable is True`。

结论：既有断言**只增不减、只严不松**。

---

## 2. 逐项核验

### P0-01 原始行情快照进入 Strict PIT —— 状态：**FIXED_AND_TESTED**

- **原始问题**：训练样本仅校验 feature snapshot 与 label 的可用时间，未校验对应原始行情快照的实际获取时间，存在以 `data_asof` 冒充"当时可获得"的风险。
- **根因**：`data_asof` / `fetched_at` / `available_at` 三义未分离；原始行情未纳入 PIT。
- **修改文件（已存在于 `7a7c9dd`）**：`app/prediction/phase1_training.py`、`app/prediction/data_versioning.py`、`app/prediction/pit_validation.py`。
- **修复方案**：训练样本新增 `source_data_snapshot_id / source_data_fetched_at / source_data_asof / source_data_available_at / source_data_pit_status / source_data_pit_evidence`；逐样本校验 ①快照存在 ②内容完整 ③`content_hash` 按内容重算一致 ④symbol / source / adjust / schema / adjust_factor_version 一致 ⑤`fetched_at <= prediction_cutoff`，或供应商历史 vintage（需可验证版本 ID + 发布时间）⑥复权因子 / 公司行为数据可获得时间符合截止时点 ⑦无法证明历史可获得 → **拒绝**。整体 **fail-closed**。`data_versioning` 明确 `fetched_at` 必须是真实抓取时间，缺失即 `None`，**不再以 `data_asof` 代替**。
- **测试方法**：`tests/test_fourth_review.py` 9 条——fetched 早于 cutoff / 晚于 cutoff / 缺失 / `data_asof` 早但 `fetched_at` 晚 / content_hash 不一致 / adjust_factor_version 缺失 / snapshot 不存在 / vendor vintage 兜底。
- **实际测试结果**：全部通过。
- **未解决风险**：真实供应商 vintage 证据依赖上游数据提供方；本地以注入 dict 覆盖纯函数级验证。
- **是否阻断 Strict PIT**：否（已强制）。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：价格类允许（需真实数据 + 日历绑定见 P1-01）。

### P0-02 全量标签读取（消除 2000 静默截断）—— 状态：**FIXED_AND_TESTED**

- **原始问题**：`get_labels()` 默认 `limit=2000`，而正式训练入口未传 limit → 静默截断，训练集不完整且无告警。
- **根因**：默认分页偏小、无总量对账、无完整性审计。
- **修改文件**：`app/prediction/phase1_store.py`（`count_labels` / `get_labels_page` / `load_all_labels`）、`app/prediction/phase1_training.py`（`build_training_dataset_from_store` 使用全量分页读取 + 完整性校验 + 审计字段）。
- **修复方案**：先查数据库总数 → 分页读取全部（不隐式使用默认 limit）→ 按 symbol / anchor_date / horizon / label_id 稳定排序 → 无重复、无遗漏 → 读取数量与数据库总数一致；若不一致则 `dataset_status="incomplete"` 且**不返回** Strict PIT 合格训练集。返回审计字段：`database_label_count / loaded_label_count / eligible_sample_count / excluded_sample_count / pagination_count / dataset_complete / dataset_status / truncation_detected`。
- **测试方法**：`test_fourth_review.py` 参数化规模 1999 / 2000 / 2001 / 5000 / 10000 + count_mismatch / duplicate / page_read_failure / count_failure / `build_dataset_from_store` 完整性校验。
- **实际测试结果**：全部通过。
- **未解决风险**：大标签量以可注入 count/page 函数模拟规模，真实 DB 覆盖中小规模。
- **是否阻断 Strict PIT**：否。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：允许。

### P0-03 订单规模与成本真实性分离 —— 状态：**FIXED_AND_TESTED**

- **原始问题**：将"指定资金 / 股数"误当作"可执行订单"；估算成本可被当作真实交易成本。
- **根因**：订单规模状态与成本状态未分离，`executable` 门禁不足，小数股可能被 `int()` 静默截断。
- **修改文件**：`app/prediction/decision/formulas.py`。
- **修复方案**：
  - `order_size_status ∈ {provided_shares, provided_capital, estimated_size, invalid_size}`；
  - `cost_status ∈ {broker_verified, user_configured, estimated_default, missing}`，默认配置仅 `estimated_default`；
  - `executable` 仅当：股数合法 + 资金足够 + 整手合法 + 真实成本已确认（`broker_verified` / `user_configured`）+ 成本配置版本有效 + 交易市场规则确认 + 涨跌停价格规则确认 + 订单价格满足 tick + 全部买卖成本按真实配置计算；
  - `solve_buy_range()` 在 `round_lot()` **之前**校验原始 `shares`（100 通过；100.5 / -100 / 0 / NaN / Inf 拒绝，除非显式 `allow_lot_rounding=True`）；
  - 每笔决策输出 `cost_config_version / cost_status / commission / stamp_tax / transfer_fee / buy_slippage / sell_slippage / fixed_fee`。
- **测试方法**：`test_fourth_review.py` 5 条（estimate 不可执行、capital + 默认成本不可执行、verified 成本可执行、小数股 / 非法股数、成本拆解字段）；`tests/test_third_review_cost.py` 收紧后仍通过。
- **实际测试结果**：全部通过。
- **未解决风险**：真实券商费率须由用户 / 券商侧提供（`broker_verified`），系统无法自证。
- **是否阻断 Strict PIT**：否。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：允许（决策数学层）。

### P1-01 交易日历 calendar_version_id 绑定 —— 状态：**FIXED_AND_TESTED**

- **原始问题**：`calendar_versions_map()` 以 `source_version` 字符串为 key，同一来源版本下不同内容可互相覆盖；PIT 依赖该字符串推断具体历史日历。
- **根因**：日历版本标识非内容寻址，可能覆盖历史日历记录。
- **修改文件**：`app/prediction/phase1_store.py`（`calendar_version_id` 列 + `calendar_version_records` 表 + by_id 查询 + 迁移）、`app/prediction/label_engine.py`（label 写 `calendar_version_id`）、`app/prediction/phase1_training.py`、`app/prediction/pit_validation.py`（PIT 按 id 取不可变记录）。
- **修复方案**：以内容 hash 生成不可变 `calendar_version_id`（`INSERT OR IGNORE`，不覆盖历史）；label / feature snapshot / training sample 保存 `calendar_version_id`；PIT 校验直接按 `calendar_version_id` 取记录，**不再**依赖 `calendar_versions_map()[version]`；旧标签若无 `calendar_version_id` 则标记 `evidence_insufficient`，不得自动绑定当前最新日历。
- **测试方法**：`test_fourth_review.py` 4 条（by_id 绑定 ok、legacy 无 id 拒绝、id 不存在拒绝、by_id 存储）；`test_phase1_gate_a.py` 中 label 绑定 `calendar_version_id`。
- **实际测试结果**：全部通过。
- **未解决风险**：旧库存量标签如无 `calendar_version_id`，仅能标记 `evidence_insufficient`，需回填后方可进入严格 OOS。
- **是否阻断 Strict PIT**：否（旧标签按证据不足处理）。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：允许（新标签）。

### P1-02 求解器 fail-closed —— 状态：**FIXED_AND_TESTED**

- **原始问题**：`solve_buy_range()` 计算了 `solve_trace.verified`，但未确保 `verified=False` 时拒绝返回可行方案。
- **根因**：独立复算与返回未强制绑定。
- **修改文件**：`app/prediction/decision/formulas.py`。
- **修复方案**：独立复算全部约束（净收益、最大亏损、净风险收益比、整手、tick、资金、真实有效价格带）；`verified=False` → `feasible=False`、`buy_high=None`、`solver_status="solver_verification_failed"`；`executable` 再叠加真实成本 / 规则确认；价格带 tick 数 > 60000 → `solver_status="resolution_limit_exceeded"`（不静默降采样后仍宣称精确最优价）。
- **测试方法**：`test_fourth_review.py` 2 条（`resolution_limit_exceeded`、`verified_true_when_feasible`）；`tests/test_buy_decision_math.py`、`tests/test_gate_b.py`、`tests/test_gate_c.py` 收紧后通过。
- **实际测试结果**：全部通过。
- **未解决风险**：极端价格带下拒绝求解（预期 fail-closed 行为），需分段求解的场景另行设计。
- **是否阻断 Strict PIT**：否。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：允许。

### 数据库兼容与历史记录 —— 状态：**FIXED_AND_TESTED**

- `phase1_store` 使用 `_ensure_columns` **幂等加列**（`multi_horizon_labels.calendar_version_id`），并新增 `calendar_version_records` 表；不删除旧历史记录、不把旧数据伪装成新数据；旧记录缺字段标记 `evidence_insufficient`；迁移幂等、可回滚。
- **测试**：`tests/test_phase1_migration.py` 覆盖空库 / 旧库升级，通过。

---

## 3. 状态汇总

| 项 | 状态 | 关键证据 |
|---|---|---|
| P0-01 原始行情 Strict PIT | FIXED_AND_TESTED | 9 条专项测试 + 全量 268 passed |
| P0-02 全量标签读取 | FIXED_AND_TESTED | 规模 1999~10000 + 完整性测试 |
| P0-03 订单 / 成本真实性 | FIXED_AND_TESTED | 5 条专项 + 既有成本测试收紧后通过 |
| P1-01 日历版本 ID 绑定 | FIXED_AND_TESTED | 4 条专项 + gate_a |
| P1-02 求解器 fail-closed | FIXED_AND_TESTED | 2 条专项 + gate_b / gate_c |
| DB 兼容 / 迁移 | FIXED_AND_TESTED | `test_phase1_migration.py` |

---

## 4. 门禁结论（对应规格第八节）

- 所有 P0：**FIXED_AND_TESTED**（`python3 -m pytest tests/ -q` → 268 passed）。
- **是否阻断 Strict PIT**：否。
- **是否阻断 Phase 2**：否。
- **是否允许进入正式 OOS 验证**：**价格类允许**；ML / 融合类按既定诚实口径（融合未证明优于最佳独立模型、需更长窗口与校准）另行评估。
- 备注：以上实现已存在于 `7a7c9dd`（基线 `4407d813` 的直接子提交）；本报告为对既有实现的独立核验与规格缺失报告之补齐，不改变代码逻辑。

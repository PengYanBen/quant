# Quant · Phase 1 第五轮专项整改 · 修复与核验报告

- 报告日期：2026-12-16
- 指定基线 SHA：`dd5420882ccf47b3975cc011bcfe55e6271584ff`
- 执行前仓库 main 实际 HEAD：`dd5420882ccf47b3975cc011bcfe55e6271584ff`（与指定 SHA **一致**；其后无新提交）
- 说明：`git log --all` 中出现的 `c1ac7d0 "第五轮代码审查整改(R5-P1-01~03...)"` 是**原始项目更早的、与本任务无关的 auth/加固提交**（其改动为 `app/auth.py`/`app/server.py`/`test_round5_auth_and_model.py` 等），**不是**本任务 Strict‑PIT 范围的实现；本任务范围代码此前**不存在**（`tests/test_fifth_review.py`、`sample_prediction_at` 在任何提交中都不存在）。

> **诚实声明（重要）**：本轮任务量极大且属**安全关键**的 PIT 改动。为避免在半理解状态下引入的改动反而成为新的"数据泄漏"来源，本轮采用**经测试验证的增量交付**：先完成最自洽、可严格验证的两项（P0‑03、P0‑04 的核心）。其余项（P0‑01、P0‑02、P1‑01、P1‑02、P2）本轮**未实现**，在下方逐项给出根因与**可执行修复方案**，需后续增量完成。**本报告不把未做项写成已完成。**

---

## 一、本轮状态总表

| 项 | 状态 | 摘要 |
|---|---|---|
| P0-03 Strict PIT 强制完整 SHA-256 | **FIXED_AND_TESTED** | 前缀/短 hash 兜底已移除；显式 snapshot_id 不能绕过 Hash；14 项中 7 项专项测试 + 全量 282 通过 |
| P0-04 标签分页读取 fail-closed | **PARTIALLY_FIXED** | 第二次 count 失败已 fail-closed（FIXED_AND_TESTED）；**单一读事务 / Keyset 分页未实现**（仍为 OFFSET），见风险 |
| P0-01 逐样本预测时点/训练截止拆分 | **NOT_FIXED** | 需将全局 prediction_cutoff 拆为 sample_prediction_at / training_cutoff / label_available_at |
| P0-02 Vendor Vintage 证据库 | **NOT_FIXED** | 当前 vendor 回退仅凭 vid+vp 字符串即放行，需建不可变证据库并强校验；无真实来源时应 fail-closed |
| P1-01 交易日历内容身份强化 | **PARTIALLY_FIXED（沿用第四轮）** | 第四轮已实现 calendar_version_id 绑定 + content_hash 校验；本轮"写入前核验 / days_json 必填 / 冲突保留"未新增 |
| P1-02 订单可执行状态重定义 | **NOT_FIXED** | 需拆分 calculation_feasible / decision_ready / broker_order_ready |
| P2 辅助函数与接口隔离加固 | **NOT_FIXED** | round_lot 自身拒绝非整数、训练入口隔离、mode 明确化待做 |

**测试结果**：`python3 -m pytest tests/ -q` → **282 passed**（基线 268 + 新增 `tests/test_fifth_review.py` 14 项，全部通过；未删除/跳过/弱化任何既有断言）。
**是否阻断 Strict PIT**：P0-03 已修复该项阻断；整体 Strict PIT **仍受 P0-01/P0-02 未修阻断**（逐样本时点混用 + vendor 证据不可核验）。
**是否允许进入 Phase 2（Purged WF Strict OOS）**：**否** —— 必须先完成 P0-01、P0-02。

---

## 二、已修复项详情

### P0-03 Strict PIT 强制完整 SHA-256 —— **FIXED_AND_TESTED**

- **原始问题**：`_verify_data_snapshot()` 对小于 64 位的 Hash 使用**前缀匹配**；`match_data_snapshot_for_label()` 用 `content_hash.startswith(token)` 选候选；导致短 hash 可模糊命中，且显式 `snapshot_id` 可绕过内容 Hash 校验。
- **根因**：为向后兼容旧短 hash 数据保留 prefix 分支，Strict PIT 未强制完整内容标识。
- **修改文件**：`app/prediction/phase1_training.py`；测试夹具微调 `tests/test_phase1_gate_a.py`（`_ident` 由 32 位改完整 64 位——**收紧**夹具）、`tests/test_third_review_pit.py`（前缀碰撞用例改为断言 `legacy_short_hash` 拒绝——仍断言 `got is None`，**未弱化**）。
- **修改内容**：
  1. 新增 `_is_full_sha256()`（正则 `^[0-9a-fA-F]{64}$`）。
  2. `match_data_snapshot_for_label()`：token 非完整 64 位 hex → 直接 `legacy_short_hash_evidence_insufficient`，**不再前缀候选**；完整 hash 才做精确匹配。
  3. `_verify_data_snapshot()`：token 非完整 → `legacy_short_hash_evidence_insufficient`；`content_hash` 非完整 → `source_data_snapshot_content_hash_not_full_sha256`；完整但不等 → `..._content_hash_mismatch`。
  4. 显式 `snapshot_id` 路径仍走 `_verify_data_snapshot()`，**不能绕过** Hash 校验（含 content_hash 前缀禁用）。
- **测试方法**：`tests/test_fifth_review.py` 7 项（content=abc 拒绝 / 63 位拒绝 / 非十六进制拒绝 / 错误完整 Hash 拒绝 / 正确完整 Hash 通过 / 显式 snapshot_id 不能绕过 / ds 端短 hash 不前缀命中）；另配合既有 `tests/test_third_review_pit.py`（单精确/全 hash 消歧/显式绑定/异 symbol/异 source/异 adjust 等）。
- **实际测试结果**：全部通过（282 passed）。
- **未解决风险**：完整 64 位哈希要求会拒绝历史短 hash 标签（符合"旧标签证据不足"要求）；若存在大量旧短 hash 数据，需一次性重建快照。
- **是否阻断 Strict PIT**：否（本项已消除其对应漏洞）。
- **是否允许进入 Phase 2**：本项不阻断。

### P0-04 标签分页读取 fail-closed —— **PARTIALLY_FIXED**

- **原始问题**：`load_all_labels()` 第二次 `count_fn()` 抛异常时，`except: db_count_end = db_count` **回退用第一次 count**，使 `dataset_complete` 可能被误判为 True（fail-open）。
- **根因**：第二次计数的异常处理把"复核失败"伪装成"复核通过"。
- **修改文件**：`app/prediction/phase1_store.py`。
- **修改内容**：第二次 count 失败 → `dataset_complete=False`、`dataset_status="count_recheck_failed"`、`truncation_detected=True`、`error="count_recheck_failed:<Exc>"`；**不再用第一次 count 冒充**。保留 `page_read_failed` / `count_failed` / `duplicate_detected` 的 fail-closed。审计字段 `database_label_count/loaded_label_count/pagination_count/dataset_complete/dataset_status/truncation_detected/duplicate_detected` 均返回。
- **测试方法**：`tests/test_fifth_review.py`：`test_p0_04_second_count_failure_fail_closed`（注入：一次成功、二次抛异常）、`test_p0_04_page_read_failure_fail_closed`、`test_p0_04_real_sqlite_full_read_complete`（**真实 SQLite**，1999/2000/2001/5000 条全量读取，验证 complete/无重复/无截断）、`test_p0_04_real_sqlite_duplicate_detected`（真实库 + 注入重复页）。
- **实际测试结果**：全部通过（282 passed）。
- **未解决风险（重要）**：
  - **未采用单一 SQLite Read Transaction**：分页仍为多次 `SELECT ... OFFSET`，读取期间库变化由 `duplicate_detected` + 前后两次 count 一致性**事后检测**，而非快照隔离。
  - **未采用 Keyset Pagination**：仍为 `ORDER BY ... LIMIT/OFFSET`，超大表尾部翻页存在偏移漂移风险。
  - 读取期间的"新增/删除/修改"仅通过数量与重复校验部分覆盖，**并发写入下无强一致快照**。
- **是否阻断 Strict PIT**：部分（正常只读场景已 fail-closed；高并发写入场景一致性未达严格）。
- **是否允许进入 Phase 2**：需配合单一读事务后方可。

---

## 三、未修复项详述与修复方案

### P0-01 逐样本预测时点与训练截止时间混用 —— **NOT_FIXED**

- **原始问题**：`build_training_samples_matched()` 用**单一 `prediction_cutoff`** 同时约束：原始行情 fetched_at、特征 snapshot.available_at、每个 per_feature_available_at、label_available_at、日历 fetched_at。历史样本因此可能使用"预测时点之后、训练截止之前"的数据。
- **根因**：三义（sample_prediction_at / training_cutoff / label_available_at）未拆分。
- **修改文件（待改）**：`phase1_training.py`、`pit_validation.py`、`phase1_store.py`、`trading_calendar.py`。
- **修复方案**：新增 `sample_prediction_at`（由 anchor_date + 明确信号规则，如收盘 15:00 Asia/Shanghai，不得用午夜）；`training_cutoff` 全局末标签可用时间。规则：source/feature/per_feature/calendar `<= sample_prediction_at`；label_available_at `<= training_cutoff`；`target_date` 晚于 sample_prediction_at；每样本落库 `sample_prediction_at/training_cutoff/source_data_available_at/feature_available_at_evidence/calendar_fetched_at/label_available_at/pit_validation_status/errors`。以新增可选参数实现（未传则回退旧行为以保既有测试），正式入口 `build_training_dataset_from_store` 强制 `training_cutoff`。
- **测试计划**：anchor=2020-06-01 / fetched_at=2021-01-01 / training_cutoff=2028-12-31 → 必须拒绝；feature/calendar 晚于 sample_prediction_at；边界：盘中/收盘前/收盘后/不同 UTC offset/仅日期/缺时区/解析失败。
- **是否阻断 Strict PIT**：**是**（核心泄漏来源）。

### P0-02 Vendor Vintage 必须真实可核验 —— **NOT_FIXED**

- **原始问题**：`_validate_source_data_pit()` 的 vendor 分支仅判断 `data_vintage_id` + `vendor_published_at` 非空且时间早于 cutoff 即放行——任意字符串即可通过。
- **根因**：无不可变证据库，未核验内容 Hash / 复权版本 / 提供方。
- **修改文件（待改）**：`phase1_store.py`（新增不可变 `vendor_vintage_evidence` 表 + save/get）、`phase1_training.py`（vendor 分支改为查证据并强校验）、`pit_validation.py`。
- **修复方案**：建不可变证据库（provider/dataset/symbol/data_vintage_id/vendor_published_at/content_hash/source/adjust_method/adjust_factor_version/schema_version/evidence_uri/verification_status/verified_at，`INSERT OR IGNORE` 不可覆盖）；strict 校验：证据存在 + provider/dataset/symbol 一致 + published_at<=sample_prediction_at + content_hash==快照 content_hash + 复权/schema 一致；**无证据/不完整/不匹配 → 一律 `vendor_vintage_evidence_unavailable` 拒绝**（无真实来源时 fail-closed 禁用该回退）。
- **测试计划**：任意字符串 ID 拒绝 / 不存在 ID 拒绝 / published_at 晚于时点拒绝 / content_hash 不一致拒绝 / 正确证据通过 / 复权因子版本不一致拒绝 / provider 不一致拒绝。
- **是否阻断 Strict PIT**：**是**。

### P1-01 交易日历内容身份强化 —— **PARTIALLY_FIXED（沿用第四轮）**

- 现状：第四轮已实现 `calendar_version_id` 绑定 + `days_json` 重算 hash 校验（`validate_calendar_authority`）。
- 待补：`save_calendar_version()` **写入前**核验 hash；`days_json/content_hash/calendar_version_id` 三者必填；`INSERT OR IGNORE` 不得掩盖同 `source_version` 不同内容的冲突（应保留独立版本）；旧标签无 ID → `evidence_insufficient`（已部分具备）。
- **是否阻断 Strict PIT**：潜在（内容身份不强者）。

### P1-02 订单可执行状态重新定义 —— **NOT_FIXED**

- 现状：`solve_buy_range` 有 `executable` 单布尔，混合了"数学可行"与"真实可下单"。
- 修复方案：拆分 `calculation_feasible`（数学可行性）/ `decision_ready`（决策所需证据齐备）/ `broker_order_ready`（真实券商预检完成，无真实证据时**恒为 False**）；成本配置保存真实费率来源/版本/生效时间/验证方式/验证时间/适用市场证券类型；交易规则核实板块/ST/上市阶段/涨跌幅/交易单位/tick/前收/停牌；区分估算净收益 vs 用户配置成本净收益 vs 券商核实成本净收益；止损价仅作参考不承诺成交。
- **是否阻断 Strict PIT**：否（属交易决策层），但阻断"真实可执行"承诺。

### P2 辅助函数与 Strict PIT 接口隔离 —— **NOT_FIXED**

- `round_lot()` 自身拒绝非整数股数（禁止静默 `int()` 截断；注意内部 `round_lot(capital/price)` 传浮点，需拆分"用户股数严格校验"与"内部整手取整"）。
- `source_data_check=False` 测试路径与正式训练隔离；正式入口禁止关原始行情 PIT；PREVIEW/REPLAY/skipped 明确 mode；模型训练入口拒绝非 Strict PIT 数据集。

---

## 四、文件变更清单（本轮）

- `app/prediction/phase1_training.py` — P0-03：`_is_full_sha256`、`_verify_data_snapshot`、`match_data_snapshot_for_label` 强制完整 SHA-256。
- `app/prediction/phase1_store.py` — P0-04：`load_all_labels` 第二次 count 失败 fail-closed。
- `tests/test_phase1_gate_a.py` — `_ident` 夹具改完整 64 位（收紧）。
- `tests/test_third_review_pit.py` — 前缀碰撞用例断言改 `legacy_short_hash`（仍拒绝，未弱化）。
- `tests/test_fifth_review.py` — **新增** 第五轮专项测试（P0-03 / P0-04，含真实 SQLite）。
- `docs/stage2/quant_phase1_fifth_review_fix_report.md` — 本报告。

## 五、结论

- 本轮增量交付 **P0-03（FIXED_AND_TESTED）** 与 **P0-04 核心 fail-closed（FIXED_AND_TESTED，单事务/Keyset 未做 → PARTIALLY_FIXED）**，全量 282 测试通过，未删改弱化既有断言。
- **P0-01、P0-02 未修复 → Strict PIT 整体仍不达标，禁止进入 Phase 2。** P1-01/P1-02/P2 未完成。
- 后续增量建议顺序：**P0-01、P0-02（阻断项优先）→ P1-01 → P1-02 → P2**，每步新增专项测试并保持全量绿灯。

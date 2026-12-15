# Quant · Phase 1 第五轮整改 · 增量 2 报告

- 执行前 main HEAD（= 指定基线）：`9f8c36e4c003554aae6bf5c1be0ae7aad5a7f59c`（其后无提交，已核实）
- 本轮提交：`e681856`（P0‑04 + P0‑02）＋ 本次提交（P0‑01 + P1‑01 + 本报告）
- 测试环境：Python 3.11.16 · pandas · numpy · pytest
- 全量测试：`python3 -m pytest tests/ -q` → **302 passed**（增量1 基线 282 → 本轮 +20；未删除/跳过/弱化任何既有断言）

---

## 一、修改文件清单

| 文件 | 改动 |
|---|---|
| `app/prediction/phase1_store.py` | P0‑04：`_load_all_labels_txn`（单一读事务 + Keyset）、`_load_all_labels_injected`、`load_all_labels` 分派；P0‑02：`vendor_vintage_evidence` 表 + `save_vendor_vintage_evidence` / `get_vendor_vintage_evidence` |
| `app/prediction/phase1_training.py` | P0‑02：`_verify_vendor_vintage` + vendor 分支 + `vendor_evidence_lookup` 参数；P0‑01：`_sample_prediction_at` + `sample_prediction_at`/`training_cutoff` 拆分 + 逐样本 PIT 证据字段；P1‑01：strict 路径启用 `require_full_content_identity` |
| `app/prediction/pit_validation.py` | P1‑01：`validate_calendar_authority` 增 `require_full_content_identity`（days_json/content_hash/id 齐全 + id↔hash 绑定） |
| `tests/test_fifth_review.py` | 新增 P0‑04 / P0‑02 / P0‑01 / P1‑01 用例（含真实 SQLite） |
| `tests/test_fourth_review.py` | vendor 用例适配为「需真实证据」（P0‑02 修正其凭字符串放行的旧预期，仍断言 allowed 但提供合规证据） |

## 二、数据库迁移

- 新增 `vendor_vintage_evidence` 表（`CREATE TABLE IF NOT EXISTS`，幂等）：`evidence_id / provider / dataset / symbol / data_vintage_id / vendor_published_at / content_hash / source / adjust_method / adjust_factor_version / schema_version / evidence_uri / verification_status / verified_at / created`，`UNIQUE(provider,dataset,symbol,data_vintage_id)`。
- 不删旧表/旧记录；旧短 hash、缺证据、缺 days_json 的记录一律判 `evidence_insufficient`，不自动补成可信记录。

## 三、逐项状态

### P0‑04 单一读事务 + Keyset Pagination —— **FIXED_AND_TESTED**
- 根因：原 `load_all_labels` 用 `OFFSET` 分页，且 count 与分页不在同一 Read Transaction。
- 修改：`_load_all_labels_txn` 用同一连接 `BEGIN…COMMIT`（WAL 快照）完成 count+全部分页+结束校验；复合键 `(symbol,anchor_date,horizon,label_id)` keyset cursor；审计字段 `transaction_snapshot_status=single_read_transaction_consistent`、`pagination_strategy=keyset`；任何异常 `transaction_failed` fail‑closed。注入式路径（`_count_fn/_page_fn`）保留供故障注入测试。
- 测试：真实 SQLite 1999/2000/2001/5000 全量读取 `complete`、无重复、无截断；第二次 count 失败 / 页读取失败 / 重复页 → fail‑closed。
- 实际结果：通过。
- 未解决风险：单事务保证快照隔离；未做多进程并发写压力测试（"读取中第二连接写入"受单一快照隔离保护，非本会话压测）。
- 阻断 Strict PIT：否。

### P0‑02 Vendor Vintage 真实性 —— **FIXED_AND_TESTED（机制）/ 真实供应商数据不可用（fail‑closed）**
- 根因：`fetched_at` 缺失时仅凭 `data_vintage_id`+`vendor_published_at` 字符串即放行。
- 修改：不可变证据库 + `_verify_vendor_vintage` 全字段校验（provider/dataset/symbol、content_hash、source、adjust_method、adjust_factor_version、schema_version、`vendor_published_at <= sample_prediction_at`、`verification_status=verified`）；无证据 → `vendor_vintage_evidence_unavailable`（fail‑closed）；`save` 冲突不静默覆盖（`ValueError`）。
- 测试：无证据拒绝 / 任意字符串 ID 拒绝 / content_hash 不符 / adjust_factor_version 不符 / symbol 不符 / published 晚于时点 / 未验证 / 正确证据通过 / 重复 ID 不同内容冲突。
- **诚实声明**：上述证据为**注入/构造**证据，非真实供应商 Vintage；生产无真实 vendor 数据源 → 该回退路径**恒 fail‑closed**。证据「真实性」依赖外部 provider，系统只能校验一致性。
- 阻断 Strict PIT：是（无真实证据即拒绝）。允许 Phase2：是（fail‑closed 安全）。

### P0‑01 sample_prediction_at / training_cutoff 拆分 —— **FIXED_AND_TESTED（拆分机制）/ PARTIALLY_FIXED（正式入口强制）**
- 根因：单一 `prediction_cutoff` 同时约束历史行情/特征/日历/标签可用时间。
- 修改：逐样本 `sample_prediction_at`（anchor_date + 信号规则，收盘=15:00 Asia/Shanghai，不用午夜）；`training_cutoff` 为全局标签截止；规则：source/feature/per_feature/calendar **<= sample_prediction_at**，label **<= training_cutoff**，`target_date > sample_prediction_at`；样本落全量 PIT 证据（`sample_prediction_at/training_cutoff/source_data_fetched_at/source_data_available_at/feature_snapshot_available_at/per_feature_available_at_evidence/calendar_fetched_at/label_available_at/pit_validation_status/validation_errors`）；结果带 `pit_mode`、`strict_pit_eligible`。
- 测试：反例 anchor=2020‑06‑01 / fetched=2021‑01‑01 / training_cutoff=2028‑12‑31 → **拒绝**（虽早于训练截止，因晚于历史预测时点）；feature / calendar 晚于 sample_prediction_at 拒绝；label 晚于 training_cutoff 拒绝；target 非晚于预测时点拒绝；legacy 不标记 strict；valid strict 通过（含全部证据字段）。
- **诚实声明（重要）**：拆分逻辑为**可选严格路径**——仅当传入 `training_cutoff` 才启用；`build_training_dataset_from_store` **未传 training_cutoff 时仍走 legacy**（标记 `pit_mode=legacy_single_cutoff`、`strict_pit_eligible=False`），为兼容既有 Gate‑A 数据集测试。**「正式训练入口强制 Strict」尚未完成 → PARTIALLY_FIXED。**
- 阻断 Strict PIT：部分（严格路径已正确；legacy 默认路径仍可产出非严格样本）。允许 Phase2：否（需先强制）。

### P1‑01 交易日历内容身份 —— **FIXED_AND_TESTED（strict 路径双向验证）**
- 修改：`validate_calendar_authority` 增 `require_full_content_identity`：`days_json + content_hash + calendar_version_id` 齐全 + 由 days_json 重算 SHA‑256 + id 绑定内容 hash（`cal-`+hash[:16]）；strict PIT 路径启用。
- 测试：full identity 通过 / hash 与 days_json 不一致拒绝 / id↔hash 不符拒绝 / 缺 days_json 拒绝 / 同 source_version 不同内容保留独立版本（真实 SQLite）。
- 未解决风险：`save_calendar_version` 写入期未做 canonical‑hash 强制（避免破坏既有调用），仅读取期严格校验；如需写入期强校验建议下一增量补。
- 阻断 Strict PIT：否（strict 路径）/ 部分（默认路径）。

## 四、正式训练入口安全（§六）—— **PARTIALLY_FIXED（诚实）**

仍存在的**旁路**（未解决，如实标注）：
1. `build_training_samples_matched(source_data_check=False)` 仍可关闭原始行情 PIT（预览/测试用）。
2. `build_training_samples`（标签级预览 helper）仍存在。
3. `build_training_dataset_from_store` 未传 `training_cutoff` 时默认 legacy，不强制 Strict。

因此 **「正式训练无法绕过 Strict PIT」尚未达成**。建议下一增量：正式入口强制 `mode=STRICT`/`training_cutoff`，禁用 `source_data_check=False`，模型训练入口校验 `strict_pit_eligible=True`。

## 五、全量测试真实输出

```
$ python3 -m pytest tests/ -q
302 passed, 1 warning in ~12s
```
- Gate A / Gate B / Gate C / 第三轮 / 第四轮 / 第五轮（增量1+2）回归：均含于 `tests/`，全绿。
- ML Integration：**未在本沙箱执行**（需大依赖/网络，arm64 xgboost 等）；不据此宣称 CI 通过。

## 六、结论与门禁

| 项 | 状态 |
|---|---|
| P0‑04 单事务 + Keyset | **FIXED_AND_TESTED** |
| P0‑02 Vendor 证据真实性 | **FIXED_AND_TESTED**（机制/fail‑closed；无真实 vendor 数据） |
| P0‑01 时点拆分 | **FIXED_AND_TESTED**（拆分）/ **PARTIALLY_FIXED**（正式入口强制） |
| P1‑01 日历内容身份 | **FIXED_AND_TESTED**（strict 路径） |
| §六 正式训练入口安全 | **PARTIALLY_FIXED**（仍有旁路） |

- **是否允许 Strict PIT**：严格路径已可用且经测试；但因 §六 旁路未闭合，**暂不允许宣称全局 Strict PIT**。
- **是否允许进入 Phase 2（Purged WF Strict OOS）**：**否** —— 需先闭合 §六（正式入口强制 + 禁用 source_data_check 旁路）。

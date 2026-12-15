# Quant · Phase 1 第五轮整改 · 增量 3 报告（Strict PIT 全链路门禁收口）

- 执行前 main HEAD（= 指定基线）：`a235fb76b07c04846edc4d46e16fad45e735d5c9`（其后无提交，已核实）
- 测试环境：Python 3.11.16 · pandas · numpy · pytest
- 全量测试（真实输出）：`python3 -m pytest tests/ -q` → **330 passed**（302 基线 + 新增 28，未删除/跳过/弱化任何既有断言）

> **最高原则复核结论（诚实，见 §八）**：本轮建立了统一门禁并测试通过，**但实际模型训练链（GBDT）当前并不消费 phase‑1 数据集，完全绕过门禁**。因此 **`STRICT_PIT_GATE ≠ PASS`，不具备进入 Phase 2 的条件。** 我没有把未完成项标成通过。

---

## 一、逐项根因、修改、前后行为

### P0‑01 封闭 Strict PIT 旁路

**根因**：
- `strict_pit_eligible` 此前由 `training_cutoff is not None` 决定，`source_data_check=False` 仍可跳过原始行情 PIT；
- `build_training_dataset_from_store` 未传 `training_cutoff` 时静默走 legacy；
- **最关键**：真实模型训练入口（`service.train_models` → `gbdt.train_and_persist(df)`）用 `data_adapter.load_history` 的**原始 df** 自建特征/标签（`_xy(df)`），**根本不经过** `build_training_dataset_from_store` 或任何 PIT 门禁。

**修改文件/函数**：
- **新增 `app/prediction/strict_pit_gate.py`**：`STRICT_PIT/PREVIEW/REPLAY` 模式；`strict_gate(dataset, mode)` 逐项校验（mode/pit_mode/dataset_complete/training_cutoff/no_excluded/has_samples/逐样本 pit_validation_status·validation_errors·sample_prediction_at·source_data_pit_status(禁 skipped)·feature_snapshot_available_at·per_feature_available_at_evidence·calendar_fetched_at·calendar_version_id·label_available_at）；`dataset_fingerprint()`；`assert_training_dataset()`（按当前内容**重算**门禁 + 校验指纹，不信任调用方的 `strict_pit_eligible`，未过即抛 `StrictPITGateError`）。
- `app/prediction/phase1_training.py`：
  - 新增 **`build_strict_dataset_from_store(symbol, *, training_cutoff, ...)`**——**唯一正式 Strict 入口**：`training_cutoff` 缺失→`ValueError`；内部强制 `source_data_check=True`（不接受关闭）；生成 `strict_gate` 门禁证据，`trainable=gate_passed`。
  - `build_training_dataset_from_store`：传入 `training_cutoff` 时→Strict + Gate；否则→legacy 且 `trainable=False / strict_pit_eligible=False`；`dataset_incomplete` 分支也标 `trainable=False`。

**修改前后行为**：
- 前：无统一门禁；`strict_pit_eligible` 可被单一参数/调用方左右；legacy 数据看似可用。
- 后：有了统一门禁 + 指纹 + `assert_training_dataset`（重算，防伪造/复用）；Strict 入口强制 `training_cutoff` 且强制原始行情 PIT。

**新增测试**：`tests/test_strict_pit_gate.py`（28 条，见 §二）。

**状态**：
- 统一 Gate 模块：**FIXED_AND_TESTED**；
- `build_strict_dataset_from_store` 强制 Strict：**FIXED_AND_TESTED**；
- `build_training_dataset_from_store` 全量强制（去 legacy 默认）：**PARTIALLY_FIXED**（为兼容既有 Gate‑A 数据集测试保留 legacy 默认，但其输出 `trainable=False` 且门禁拒绝其进入训练）；
- `source_data_check=False` 旁路：**PARTIALLY_FIXED**（Strict 入口禁用它、门禁拒绝 `skipped`；但低层 `build_training_samples_matched(source_data_check=False)` 仍存在，仅用于预览/测试）；
- **所有模型训练入口统一过 Gate：NOT_FIXED（关键未解决，见 §八）**。

### P0‑02 Vendor Vintage 证据链完整化 —— **NOT_FIXED（本轮未做）**
- 根因：`data_snapshot_metadata` 生产快照未持久化 provider/dataset/data_vintage_id 等；`save_vendor_vintage_evidence` 允许调用者传 `verification_status="verified"`，无真实供应商验证适配器。
- 现状：增量2 已有不可变 `vendor_vintage_evidence` 表 + `_verify_vendor_vintage` fail‑closed；本轮**未**补字段完整性、未建真实 adapter、未阻断调用者伪造 verified。
- 状态：**NOT_FIXED**（需下一增量：快照字段完整化 + 可信验证适配器或明确 unsupported + 全反例）。

### P1‑01 日历写入期/读取期统一严格 —— **PARTIALLY_FIXED**
- 根因：`save_calendar_version` 未在写入期强制 canonical hash（信任调用者 content_hash）；cvid 仍为 16 位前缀。
- 现状：读取期（strict 路径）已双向校验（增量2：days_json+content_hash+id↔hash）；**写入期 canonical 强制 + 完整 SHA id 未做**。
- 状态：**PARTIALLY_FIXED**。

### P0‑04 分页并发验证（10000 + 多连接）—— **PARTIALLY_FIXED**
- 现状：增量2 已实现单一读事务 + Keyset（真实 SQLite 1999/2000/2001/5000 已验证）。
- 本轮**未新增** 10000 条 + 多连接并发写（读快照一致）专项测试。
- 状态：**PARTIALLY_FIXED**。

---

## 二、新增测试（本轮）

`tests/test_strict_pit_gate.py`（28 条）：
`test_gate_valid_dataset_passes`、`test_gate_preview_mode_rejected`、`test_gate_dataset_complete_false_rejected`、`test_gate_training_cutoff_missing_rejected`、`test_gate_excluded_samples_rejected`、`test_gate_empty_dataset_not_trainable`、`test_gate_skipped_source_data_rejected`、`test_gate_sample_validation_error_rejected`(参数化 9 类反例)、`test_gate_feature_available_missing_rejected`、`test_gate_per_feature_evidence_missing_rejected`、`test_gate_calendar_fetched_missing_rejected`、`test_gate_calendar_version_id_missing_rejected`、`test_gate_sample_prediction_at_missing_rejected`、`test_assert_rejects_preview_dataset`、`test_assert_rejects_legacy_pit_mode`、`test_assert_rejects_replay_pit_mode`、`test_assert_pass_valid`、`test_assert_fingerprint_tamper_detected`、`test_assert_rejects_caller_forged_eligibility`、`test_build_strict_dataset_requires_training_cutoff`。

> 诚实声明：门禁测试用**构造数据集**验证门禁逻辑（非真实供应商证据、非真实历史 PIT 数据）；这些是门禁单元反例，用于证明"不合格 → 拒绝"，不是"真实数据通过"。

## 三、测试真实结果

```
$ python3 -m pytest tests/ -q
330 passed, 1 warning in ~12s
$ python3 -m pytest tests/test_strict_pit_gate.py -q
28 passed
```
Gate A / B / C / 第三/四/五轮回归：含于 `tests/`，全绿。
**ML Integration：未执行**（大依赖/网络，arm64），不据此宣称通过。

## 四、CI

**GitHub Actions 未在本沙箱运行/不可观测**；仓库有 `.github/workflows/ci.yml`，push 可能触发但无法拿到真实 run 链接/Job 结果。**不编造 CI 链接。**

## 五、Strict PIT Gate 架构

- 唯一准入接口：`strict_pit_gate.strict_gate()`（生成不可变结果：`gate_version/gate_passed/dataset_fingerprint/sample_count/eligible_sample_count/rejected_sample_count/checks/failure_reasons/strict_gate_status/strict_gate_verified_at`）。
- `assert_training_dataset()`：训练入口唯一口径，**按当前内容重算**门禁 + 指纹校验；防调用方伪造 `strict_pit_eligible`、防复用旧门禁结果、防篡改数据。
- 模式：`STRICT_PIT` 可训练；`PREVIEW/REPLAY` 不可训练（门禁拒绝）。

## 六、所有模型训练入口清单（现状：**均未接入 Gate**）

| 入口 | 现状 |
|---|---|
| `service.train_models(codes)` → `gbdt.train_and_persist(df, code)` | 用原始 df 自建特征/标签（`_xy`），**绕过 phase‑1 数据集与门禁** |
| `models/machine_learning/gbdt.py`: `run_lightgbm` / `run_xgboost` / `fit_models` / `train_and_persist` | 同上，raw df |
| `models/runner.run_all_models(df, code, ...)` | raw df |
| `backtest/walk_forward.py: run_backtest` | 逐日 raw df |
| `backtest/compare.py: run_compare` | 逐日 raw df |

**结论：没有一个训练入口调用 `build_strict_dataset_from_store` 或 `assert_training_dataset`。门禁当前"悬空"。**

## 七、尚未解决的问题（诚实）

1. **【最关键】GBDT 训练链不消费 phase‑1 数据集 → 绕过 Strict PIT 门禁**。要闭合需把 `gbdt.train_and_persist`/`run_lightgbm/xgboost`/`runner`/`walk_forward` 改为消费 `build_strict_dataset_from_store` 产出的、经 `assert_training_dataset` 通过的训练样本（含其在 sandbox 无权威日历时 strict 集为空 → 训练将 fail‑closed，属"数据不足则空集"的正确行为，但会改变现有模型功能）。
2. P0‑02：行情快照 provider/dataset/data_vintage_id 字段完整化 + 真实 vendor 验证适配器（无源→unsupported/fail‑closed）+ 防伪造 verified。
3. P1‑01：`save_calendar_version` 写入期 canonical hash 强制 + 完整 SHA‑256 内容 id（去 16 前缀）。
4. P0‑04：10000 条 + 多连接并发读快照一致性真实 SQLite 测试。
5. `build_training_dataset_from_store` 去 legacy 默认（改为强制 `training_cutoff`），并同步更新依赖其 legacy 行为的 Gate‑A/第四轮测试到"权威日历 + 全证据"。

## 八、是否具备进入 Phase 2 的条件 —— **否**

- 虽已建立统一门禁并通过专项测试，**但实际模型训练入口（GBDT）未接入门禁、仍用原始 df 训练** → 不合格/非 Strict 数据仍可能进入真实训练 → 违反最高原则。
- P0‑02 / P1‑01(写入期) / P0‑04(并发) 未完成；CI 未验证。
- 故 **`STRICT_PIT_GATE = NOT PASS`，禁止进入 Phase 2 Strict OOS，不得宣称已具备严格历史样本外验证能力。**

## 九、门禁总表

| 项 | 状态 |
|---|---|
| 统一 Strict PIT Gate 模块 | **FIXED_AND_TESTED** |
| `build_strict_dataset_from_store` 强制 Strict | **FIXED_AND_TESTED** |
| `build_training_dataset_from_store` 全量强制 | **PARTIALLY_FIXED**（legacy 默认保留，输出 trainable=False） |
| source_data_check=False 旁路 | **PARTIALLY_FIXED** |
| 所有模型训练入口统一过 Gate | **NOT_FIXED（关键）** |
| P0‑02 证据链完整化/防伪造 | **NOT_FIXED** |
| P1‑01 写入期 canonical + 完整 SHA id | **PARTIALLY_FIXED** |
| P0‑04 10000+并发 | **PARTIALLY_FIXED** |
| CI | **未运行/不可观测** |

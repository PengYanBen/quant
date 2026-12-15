# Quant · Phase 1 第五轮整改 · 增量 4A 报告（Strict PIT Gate 与训练链闭合）

- 执行前 main HEAD（= 指定基线）：`99eb87df11d0f4b59a6cb34311ed40e6153d0314`（其后无提交，已核实）
- 测试环境：Python 3.11.16 · pandas · numpy · pytest
- 全量测试（真实输出）：`python3 -m pytest tests/ -q` → **343 passed**（330 基线 + 13 新增；未删除/跳过/弱化任何既有断言）

> **结论先行（诚实）**：本轮完成了 **Strict PIT Gate 内容指纹完整化 + 独立 PIT 时间验证** 与 **训练链闭合（原始 DataFrame 绕过被彻底封堵：train_and_persist / fit_models / run_lightgbm / run_xgboost / service.train_models 全部拒绝 raw df，只接受经 Gate 的严格训练矩阵）**。但因①Phase1 标签 schema（单目标收益）与旧 GBDT（high/low/close 三目标）不一致、②沙箱无权威日历/真实历史 PIT 数据，**端到端的"合格模型训练"当前 fail-closed（不产出模型）**；且 **Vendor Vintage 真实性 / 日历写入期 Hash / 10000 并发测试仍未解决 → 保留 NOT PASS**。故**整个 `STRICT_PIT_GATE` 仍 ≠ PASS**，仅本轮训练链闭合这一局部达成。

---

## 一、修改文件清单

| 文件 | 类型 | 说明 |
|---|---|---|
| `app/prediction/strict_pit_gate.py` | 重写 v2 | 完整内容指纹 + 独立 `verify_pit_times` |
| `app/prediction/strict_training_matrix.py` | 新增 | 从持久化快照构建 X/y 严格训练矩阵 |
| `app/prediction/models/machine_learning/gbdt.py` | 修改 | `train_and_persist`/`fit_models` 拒绝 raw df；`_run` 冷缓存禁止 raw-df 训练；新增 `_train_matrix` |
| `app/prediction/service.py` | 修改 | `train_models` 改为经 Gate 的严格矩阵；修复 `from .models import gbdt` 旧 bug（应为 `.models.machine_learning`） |
| `tests/test_strict_pit_gate.py` | 修改 | 夹具补全证据字段以适配更强的 v2 时间验证（收紧，非弱化） |
| `tests/test_strict_training_matrix.py` | 新增 | 矩阵构建/对齐/NaN·Inf/指纹 单测 |
| `tests/test_training_chain_gate.py` | 新增 | 训练入口拒绝 raw df / service fail-closed |
| `docs/stage2/quant_phase1_fifth_review_increment4a_report.md` | 新增 | 本报告 |

## 二、原始根因

1. **Gate 指纹不完整**：旧 `dataset_fingerprint` 只含少量样本元数据（sample_id/snapshot_id 等），未覆盖 feature/label 数值与各内容 hash —— 无法发现"数值被篡改但 id 不变"。
2. **Gate 只信 `pit_validation_status`**：未独立验证时间关系，若上游把 status 标成 passed 则门禁放行，存在证据造假风险。
3. **训练链绕过**：`service.train_models`→`gbdt.train_and_persist(df)`→`_fit(df)`→`_xy(df)` 用**原始行情 df 自建特征/标签训练**，完全不经过 Phase1 数据集与门禁；`_run`（预测）冷缓存时也在 raw df 上训练；`compare` 重训练同理。这是"原始 DataFrame 绕过 PIT Gate"的根因。
4. **【附带发现】`service.train_models` 的 `from .models import gbdt` 本身是错的**（gbdt 在 `.models.machine_learning.gbdt`），此前该入口一旦被调用即 `ImportError`。

## 三、修改前后数据流

- **前**：`train_models(codes)` → `data_adapter.load_history(code)`(原始 df) → `gbdt.train_and_persist(df)` → `_fit(df)`(raw df 上建特征/标签) → 持久化。**全程无 PIT 门禁**。
- **后**：`train_models(codes, training_cutoff)`：
  - 无 `training_cutoff` → **fail-closed**（`training_cutoff_required_fail_closed`，绝不退回 raw df）；
  - 否则 `strict_training_matrix.build_strict_training_matrix(code, training_cutoff)`：
    `build_strict_dataset_from_store` → (feature/label/source 快照 → X/y) `build_matrix_from_samples` → `strict_gate`（完整指纹 + 独立时间验证）→ 未过/空 → `trainable=False` → fail-closed；
  - `trainable` → `gbdt.train_and_persist(matrix)`：`assert_training_matrix`（重算 Gate + 指纹）→ `_train_matrix`（在矩阵 X/y 上训练，产出可追溯到 `matrix_fingerprint`）。
- `gbdt.train_and_persist(raw_df)` / `fit_models(raw_df)`：直接 `StrictPITGateError`。
- `_run`(run_lightgbm/run_xgboost) 冷缓存：**不再用 raw df 训练**，返回 `available=False`（`source=gate_blocked`）。

## 四、所有训练入口清单 & Gate 接入情况

| 入口 | 现状 |
|---|---|
| `service.train_models` | ✅ 经 `build_strict_training_matrix` + Gate；无 cutoff/空数据 → fail-closed；拒绝 raw df |
| `gbdt.train_and_persist` | ✅ 拒绝 raw df；仅接受经 `assert_training_matrix` 的严格矩阵 |
| `gbdt.fit_models` | ✅ 拒绝 raw df；仅接受经 Gate 的严格矩阵 |
| `gbdt.run_lightgbm` / `run_xgboost`（`_run` 训练分支） | ✅ 禁止 raw-df 训练（冷缓存 fail-closed，仅可加载已训练产物） |
| `runner.predict_equity_bundle` ML 训练调用 | ⚠️ 间接：其内部训练走 `fit_models`（已设防），但**未单独加显式 Gate 断言**（依赖 fit_models 守卫），标 PARTIAL |
| `backtest/compare.py` 滚动重训练 | ⚠️ 未显式改造；其训练经 `fit_models`/`predict_equity_bundle`，受 fit_models 守卫保护，但**未单独加 Gate**，标 PARTIAL |

## 五、指纹验证方案

`dataset_fingerprint(obj)` = SHA-256( canonical JSON( 每样本：sample_id/symbol/anchor_date/horizon/sample_prediction_at/training_cutoff/feature_snapshot_id/source_data_snapshot_id/label_id/calendar_version_id/pit 状态/各 available_at/**per_feature_available_at_evidence/feature_values/label_values**/source_data_content_hash/feature_snapshot_content_hash/calendar_content_hash/vendor_vintage_evidence/feature_schema_version/label_calculation_version/validation_errors ) + 数据集级 training_cutoff/prediction_cutoff/pit_mode/dataset_complete/excluded_count/版本 )。
- `assert_training_dataset` **重算** Gate + 校验指纹；矩阵另有 `matrix_fingerprint`（X/y 全精度 + 列 + 顺序 + cutoff），`assert_training_matrix` 复算比对。
- 特征/标签数值变化、时间证据变化、样本内容变化 → 指纹改变 → 复算不一致 → 拒绝。缺指纹/缺门禁记录 → 拒绝。调用方伪造 `strict_pit_eligible` 无效（按内容重算）。

## 六、PIT 时间验证方案（独立，不信 status）

`verify_pit_times(obj)` 逐样本独立校验（Asia/Shanghai 统一时区，缺失/非法时间 fail-closed）：
source_data_available_at ≤ sample_prediction_at；feature_snapshot_available_at ≤ sample_prediction_at；逐 per_feature_available_at ≤ sample_prediction_at；label_available_at ≤ training_cutoff；target_date > sample_prediction_at；calendar_fetched_at ≤ sample_prediction_at；vendor_published_at(若声明) ≤ sample_prediction_at。任一失败 → 门禁拒绝。

## 七、新增测试与实际输出

新增 13 条：
- `tests/test_strict_training_matrix.py`(8)：build+gate 通过、NaN 特征拒绝、Inf 标签拒绝、缺快照拒绝、缺证据 id 拒绝、列不一致拒绝、指纹稳定/随标签·特征变化、Strict 入口强制 cutoff。
- `tests/test_training_chain_gate.py`(5)：`train_and_persist(raw_df)` 抛错、`fit_models(raw_df)` 抛错、`run_lightgbm/run_xgboost(raw_df)` 返回不可用、`service.train_models` 无严格数据 fail-closed。
- 另 `tests/test_strict_pit_gate.py` 夹具补全证据（原有 28 条仍全绿）。

真实输出：
```
$ python3 -m pytest tests/ -q
343 passed
$ python3 -m pytest tests/test_strict_training_matrix.py tests/test_training_chain_gate.py -q
13 passed
```

## 八、GitHub Actions 真实运行结果

**未运行/不可观测**：本沙箱无法触发/查看 GitHub Actions；不编造 CI 链接与 Job 状态。ML Integration 未执行。（如实标注）

## 九、尚未解决的问题（诚实，保留 NOT PASS）

1. **端到端 GBDT 合格训练未打通（功能性 fail-closed）**：Phase1 严格标签为"单目标收益"，与旧 GBDT 的 high/low/close 三目标×五分位 **schema 不一致**；本项目严格训练矩阵当前 `_train_matrix` 只做单目标回归，**未替代原三目标预测模型**。加之沙箱**无权威交易日历/真实历史 PIT 数据** → 严格矩阵为空 → **训练 fail-closed（不产出模型）**。因此 ML 预测当前为 fail-closed（不可用）。这是"数据不合格就拒绝训练"的正确安全后果，但意味着"合格模型训练"功能尚未恢复。
2. **Vendor Vintage 真实性**：仍为 NOT PASS（字段完整化 / 真实供应商验证适配器 / 防伪造 verified 未完成）。
3. **日历写入期 canonical Hash / 完整 SHA id**：仍为 NOT PASS（仅读取期 strict 校验）。
4. **P0-04 10000 条 + 多连接并发测试**：仍为 PARTIAL。
5. `compare.py` / `runner.predict_equity_bundle` 未独立加显式 Gate 断言（依赖 fit_models 守卫）。

## 十、是否允许进入下一增量

- **本轮唯一核心目标（消除原始 DataFrame 绕过 PIT Gate）已达成并测试通过**：所有正式训练入口拒绝 raw df，只接受经 Gate 的严格矩阵；预测路径冷缓存禁止 raw-df 训练。**这是安全上的关键闭合。**
- 但 **整个 `STRICT_PIT_GATE` 仍 ≠ PASS**：Vendor / 日历写入期 / 10000 并发仍未解决，且端到端 GBDT 合格训练因 schema 与数据不足仍 fail-closed。
- **建议下一增量（4B）**：①打通严格标签与 GBDT 三目标 schema（用 multi_horizon_labels 的 high/low/close 目标，或统一预测目标）；②`_train_matrix` 产出可被预测链消费的三目标分位模型；③给 `compare`/`runner` 加显式 Gate 断言；④补齐 Vendor 真实性 + 日历写入期 + 10000 并发。
- **不建议现在进入 Phase 2**：Phase 2 仍需上述 + 真实历史 PIT 数据就绪。

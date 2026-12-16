# Quant 系统代码审查报告：bbe23a1 增量 7 独立审查

- 仓库：[`PengYanBen/quant`](https://github.com/PengYanBen/quant)
- 分支：`main`
- 审查基准：`bbe23a1f9f030b4f79277ecad698f0893a037342`
- 对比基线：`fd2ce259a40a576e07410881af351f55463ede61`
- 审查日期：2026-12-16
- 审查方式：读取指定 commit 下的实际源文件、测试文件、提交差异及该 commit 对应的 GitHub Actions Job 日志；没有把 Agent 的总结当作代码证据。
- 报告性质：独立代码审查和下一阶段任务说明；本报告未修改或推送 GitHub 仓库。

---

## 1. 总体结论

**本次增量 7 在“fixture 工程链路”上确实完成了 3×5 模型训练、模型文件保存/加载和预测函数，但还不能认定正式生产 Strict PIT 多目标训练链已经闭环。当前版本不应作为生产交易决策就绪版本验收。**

原因不是单一问题，而是存在三个关键断点：

1. **正式训练 API 没有接入新多目标 Trainer。** `/models/train` 仍调用旧的 `strict_training_matrix`，其 `y` 仍为单列 `adjusted_return` 列表；`service.train_models()` 没有调用新模块 `build_dataset_from_frame` 或生产快照版的多目标 Dataset Builder。因此，新 15 模型分支并未成为正式训练 API 的训练路径。
2. **Compare 的 fixture 训练产物与生产模型注册表共用存储。** Compare 在 Strict Gate 拒绝原始 DataFrame 后，回退到 `fixture_mode=True`，并调用 `train_and_persist_artifact()` 写入默认 `PREDICTION_MODEL_DIR`。生产 GBDT 运行时在缓存 miss 时读取同一个 `ModelArtifactRegistry.latest`，但 `load()` 没有拒绝 `dataset_source=frame_fixture`。这打破了 fixture 与生产 Strict PIT 产物应隔离的边界。
3. **GitHub Actions Run #25 整体失败。** `ml-integration` 的 Full pytest 确实通过 `370 passed`，但 `core-pytest` 因未安装 LightGBM 而出现 `4 failed, 1 error`。所以不能把本次提交描述为 GitHub CI 全绿。

此外，还发现：样本标签固定为下一条 K 线而非指定交易日历 T+N；模型没有 horizon 元数据；Vintage cutoff 校验存在宽松窗口和异常忽略；成本证据仍未绑定滑点和 config_version；时间退出字段为空时仍可报告 `ready`；XGBoost 可能退化成平方误差模型却被当作分位模型。

### 当前验收状态

| 能力 | 独立审查状态 | 说明 |
|---|---|---|
| GitHub 提交同步 | 已确认 | `bbe23a1` 相比 `fd2ce25` ahead 1 commit，9 个文件变更 |
| Core Syntax / Selftest | PASS | Run #25 对应 Job 成功 |
| Core pytest | **FAIL** | `365 passed, 4 failed, 1 error`，原因是 Core Job 没装 LightGBM，而新测试无条件调用 LightGBM |
| ML Integration Full pytest | PASS | 日志明确 `370 passed` |
| Fixture 三目标×五分位 Trainer | PARTIAL / 工程验证通过 | 只证明 DataFrame fixture 路径，不证明生产快照路径 |
| 模型产物保存 / Reload | PARTIAL | Fixture 用例覆盖；生产 API 未接入该路径，注册表也未隔离 fixture 产物 |
| 正式 `/models/train` 多目标训练 | **NOT FIXED** | 仍走旧单目标矩阵 |
| Compare 逐 Fold Strict PIT | **NOT FIXED** | 实际走 `frame_fixture_causal_cutoff`，不是 Strict PIT Gate |
| P0-02 真实 Vintage | PARTIAL | 仍缺与不可变快照/Vendor Registry 的完整核验；新增 cutoff 逻辑仍有绕过条件 |
| P0-03 规则/成本 Registry | PARTIAL | 字段及部分费率绑定收紧，但来源、版本、滑点和交易日适用性仍不完整 |
| P0-04 时间退出 | PARTIAL | 字段已透传，但时间退出为空仍可能返回 `status=ready`；买入下界仍由外部传入 |
| 可解释买卖与净收益 | NOT READY | 缺少生产 Strict 预测、完整成本证据和交易路径回测闭环 |

---

## 2. 提交与 CI 核验

### 2.1 提交差异

GitHub compare 显示：`fd2ce25...bbe23a1` 为 1 个提交，ahead 1、behind 0。变更文件与 Agent 所述一致，共 9 个：

- `app/prediction/api.py`
- `app/prediction/backtest/compare.py`
- `app/prediction/decision/formulas.py`
- `app/prediction/models/machine_learning/gbdt.py`
- `app/prediction/models/multitarget.py`（新增）
- `app/prediction/multi_horizon.py`
- `tests/test_multitarget_closed_loop.py`（新增）
- 两份 round2 审查/整改 Markdown 文档

### 2.2 GitHub Actions Run #25

[GitHub Actions Run #25](https://github.com/PengYanBen/quant/actions/runs/49705491785)

| Job | 结果 | 证据 |
|---|---|---|
| `core-syntax-and-selftest` | SUCCESS | Python / JS 语法检查和 Core Prediction Selftest 成功 |
| `ml-integration` | SUCCESS | 安装 `requirements-prediction.txt` 后运行 Prediction Selftest WITH ML、Full pytest WITH ML；日志末尾为 `370 passed` |
| `core-pytest` | **FAILURE** | 基础依赖未安装 `lightgbm`，新增测试在训练 fixture 时导入失败；日志末尾 `4 failed, 365 passed, 1 error` |

失败测试来自 `tests/test_multitarget_closed_loop.py`：

- `test_each_target_five_quantiles`（fixture setup error）
- `test_persist_reload_predict`
- `test_corrupt_artifact_rejected`
- `test_feature_schema_mismatch_rejected`
- `test_runtime_loads_persisted_artifact`

共同原因：`ModuleNotFoundError: No module named 'lightgbm'`。

`.github/workflows/ci.yml` 的 `core-pytest` 只安装 FastAPI、Pandas、NumPy 等基础依赖；但 `test_multitarget_closed_loop.py` 的 module fixture `trained` 和多个测试直接调用 `train_quantile_models(..., "lightgbm")`，没有 `pytest.importorskip()` 或 ML marker。因此 Core Job 与测试依赖声明不一致。

**整改建议：**

- 保留 Core Job 只安装基础依赖的设计；给仅依赖 LightGBM/XGBoost 的测试加明确的可选依赖 skip/marker，让 `core-pytest` 不因未安装的可选后端失败。
- `ml-integration` 必须继续安装完整 ML 依赖并运行全量测试，确保相关测试不是只被跳过。
- 或者明确把 LightGBM 提升为 Core pytest 必需依赖；但这会改变 Core Job 原本“仅主依赖”的职责。优先建议采用测试标记方式。
- 不允许通过删除多目标模型测试或把 ML Integration 的测试改成 SKIP 来修复 CI。

---

## 3. P0-01：新多目标模型没有接入正式生产训练 API

**优先级：P0（严重）**

### 3.1 代码证据

新模块 `app/prediction/models/multitarget.py` 的 `build_dataset_from_frame()` 明确要求 `fixture_mode=True`，并在 `fixture_mode=False` 时拒绝运行。它从普通价格 DataFrame 调用 `feature_engineering.build_features()` / `build_labels()` 生成三个标签。

关键限制：

- `build_dataset_from_frame()` 注释明确说明只用于工程链路/测试夹具；
- `feature_engineering.build_labels()` 使用 `shift(-1)`，生成下一条 DataFrame 记录的 `high/low/close` log-return；
- 此 Builder 没有从 Phase1 的不可变行情快照、Vendor Vintage Registry、feature snapshots 和 matured label snapshots 读取已验证样本；
- 其返回 `source="frame_fixture"`，且 `prediction_cutoff` 只被写入返回对象，没有用于数据集过滤或 PIT 证据验证。

但正式 API 仍然走旧链：

`api.models_train()` → `service.start_train_task()` → `service.train_models()` → `strict_training_matrix.build_strict_training_matrix()` → `gbdt.train_and_persist()`。

在 `strict_training_matrix.build_matrix_from_samples()` 中，标签仍是：

```python
yv = lab.get("adjusted_return", lab.get("raw_return"))
row["label_values"] = {"adjusted_return": float(yv)}
y.append(float(yv))
```

因此 `matrix["y"]` 是单一数值列表，不是 `{"high": [...], "low": [...], "close": [...]}`。

`gbdt._train_matrix()` 只有在 `matrix["y"]` 为包含 `high/low/close` 的 dict 时才调用新 `multitarget.train_quantile_models()`；旧路径仍进入 scalar y 分支。该分支只执行一次 `model.fit()` 并返回元数据，没有生成 `ModelArtifactRegistry` 的 15 模型产物。

此外，`service.train_models()` 没有修改，仍没有调用新 `multitarget` 训练方法。API 的 training_cutoff 必填修复，只保证截止日期参数传到了旧训练入口，不代表多目标生产训练已经接通。

### 3.2 影响

- Agent 提供的 340 样本、15 模型运行示例证明的是 `fixture_mode=True` 工程链路，不是正式 `/models/train` 链路。
- 用户真正使用 `/models/train` 时，仍然没有生成正式可用的 3×5 多目标 artifact。
- 旧 Strict Dataset 中 `y` 是单个 `adjusted_return`。其上游 `phase1_training.build_training_samples_matched()` 只有在 horizon 参数不为空时才过滤标签；当前 `service.train_models()` 调用 `build_strict_training_matrix()` 时没有传 horizon。若存储中存在多个 horizon 的成熟标签，必须防止不同 horizon 的单目标收益样本混合到同一模型训练目标。
- 新的 15 模型产物因此还不能代表生产产品已经具备 T+1/T+3/T+5 的各自预测能力。

### 3.3 解决方案

1. 扩展 Phase1 `label_engine` 和持久化 Schema：每个 horizon 分别生成 high、low、close 三个目标标签；保存 `horizon_id`、anchor、target_date、target OHLC、label_available_at、调整口径、计算版本、源快照引用。
2. 增加 `build_multitarget_dataset_from_store(symbol, horizon_id, training_cutoff, prediction_cutoff, ...)`：必须读取 Phase1 不可变快照及已成熟标签；调用现有 PIT Validator / Strict PIT Gate；只输出经过 Gate 的 `ValidatedMultiTargetDataset`。
3. 对每一个 horizon 独立建模：T+1、T+3、T+5 分别拥有独立模型产物，不允许把不同 horizon 的 label 混到同一个 y 中。
4. 修改正式 `service.train_models()`：必须按明确 horizon 调用上述 Store Builder，再调用 `train_and_persist_artifact()`；禁止生产 API 使用 `build_dataset_from_frame(..., fixture_mode=True)`。
5. Registry Manifest 强制记录 `horizon_id`、严格 Gate 状态、样本数、excluded count、snapshot IDs / vendor vintage refs、training_cutoff、prediction_cutoff、feature/label schema、matrix fingerprint。
6. 模型加载要求匹配请求的 symbol、horizon、model_type、schema、training cutoff 和生产用途；不能只根据 symbol/kind 读取一个无区分的 `latest`。

### 3.4 验收标准

- 对 T+1/T+3/T+5 各自从 Phase1 Store 构建严格多目标数据集；每个训练样本的三个标签均精确匹配相同的 symbol、anchor、horizon、target_date 和 source snapshot。
- 样本不足、标签未成熟、未来数据、Vendor Vintage 缺失、复权因子不一致时必须 BLOCKED。
- 正式 `/models/train` 返回的每个产物均能查到 3×5 模型、horizon、Strict Gate 证据和 artifact ID。
- 重启服务后按 symbol + horizon + model type 加载对应 artifact，生成三目标五分位预测。
- 使用测试夹具时必须明确 `fixture/test` 用途，不能被生产 runtime 加载。

---

## 4. P0：Compare Fixture 产物可污染生产 Model Registry

**优先级：P0（严重）**

### 4.1 代码证据

`app/prediction/backtest/compare.py` 当前流程：

1. 每次重训先调用 `_gbdt.fit_models(sub, _kind)`；该方法会拒绝原始 DataFrame。
2. `except Exception` 捕获所有异常，然后调用 `build_dataset_from_frame(sub, ..., fixture_mode=True)`。
3. 调用 `train_and_persist_artifact(_ds, code, _kind, ...)`，写入默认 `ModelArtifactRegistry()`。
4. Registry 默认目录就是 `PREDICTION_MODEL_DIR`，并更新该 symbol/kind 目录的 `latest.json`。

生产预测路径 `gbdt._run()` 在 `use_cache=True` 且旧 bundle 未命中时，也调用同一个 `ModelArtifactRegistry().load(code, kind)`，但没有传 `expected_fingerprint`，并直接使用 Registry 返回的模型。

`ModelArtifactRegistry.save()` 会记录 `dataset_source`，例如 `frame_fixture`；但是 `load()` 没有检查 `dataset_source`，也没有检查 `strict_gate_status` 或用途字段。因此，Compare 写入的 fixture 模型可以成为生产预测 runtime 读取的 latest 模型。

### 4.2 影响

这不是普通的测试路径复用问题，而是生产模型来源隔离失效：

- 回测任务可能把一个 `frame_fixture` 模型设置为该股票/模型类型的 latest；
- 随后的在线预测在缓存 miss 时可能读取这个 fixture 模型；
- 该模型没有真实 Vendor Vintage / immutable snapshot 的生产 Strict PIT 证据；
- Registry 当前没有在加载时拒绝它。

因此，单纯在 Dataset Builder 中要求 `fixture_mode=True` 并不足以保护生产边界。必须在 artifact 保存和加载两端都强制用途隔离。

### 4.3 解决方案

- 将 artifact 按用途完全隔离：`production/`、`backtest/<run_id>/<fold_id>/`、`fixture/`；不允许三者共用 latest pointer。
- Compare Fold 产物写入该 backtest run 的临时/独立目录，不能写生产 `PREDICTION_MODEL_DIR`。
- Registry Manifest 增加不可伪造的用途字段（例如 `artifact_purpose=production|backtest|fixture`）；生产 load 必须只加载 `production` 且 `strict_pit_passed=true`、Vendor Vintage 证据引用完整的 artifact。
- `load()` 必须拒绝 `dataset_source=frame_fixture`、缺少 Strict Gate 证明、未知用途或 horizon 不匹配的产物。
- Compare 不允许对所有异常都回退到 fixture。仅在明确的 Strict Gate 拒绝时记录 unavailable / non-strict；生产回测如果没有可验证历史 Vintage，必须把结果标为估算或不可用，不能把它升级为 Strict。
- `latest.json` 应按 symbol + horizon + model type + purpose 分区；更新时采用临时文件 + fsync + atomic replace；增加进程锁，避免并发 Compare / Train 覆盖指针。

### 4.4 验收标准

- 先执行 Compare，然后查询生产 Registry，生产 latest artifact 不得变化。
- 生产 runtime 尝试加载 `dataset_source=frame_fixture` 时必须明确拒绝并记录原因。
- fixture artifact、backtest artifact 和 production artifact 目录、指针均隔离。
- Compare 对缺少历史 Vintage 的 Fold 明确返回 `strict_pit_passed=false`，不能写成 Strict Gate 通过。

---

## 5. P1：新多目标 Dataset 的标签时间定义仍不满足交易日历与多周期要求

### 5.1 代码证据

`feature_engineering.build_labels()` 使用：

- `high.shift(-1) / close`
- `low.shift(-1) / close`
- `close.shift(-1) / close`

这表示下一条 DataFrame K 线，不一定是交易日历定义的 T+1。遇到单只股票停牌、缺 K 线或数据缺口时，下一条记录可能落在 T+2 或更晚。

`build_dataset_from_frame()` 当前固定使用下一条记录构建标签，没有 `horizon_id` / `target_date` 字段，也没有利用权威交易日历精确定位 T+1/T+3/T+5。

新 artifact Manifest 也没有 horizon 字段。

### 5.2 影响

- 不同股票停牌/缺行情时，实际预测跨度可能不相同，却被当作同一训练目标。
- 新 15 模型不能证明分别支持 T+1/T+3/T+5。
- MAE、分位数覆盖率和交易计划可能在不同实际跨度上混合，解释性下降。

### 5.3 解决方案

以权威交易日历计算 `target_date = next_trading_day(anchor_date, horizon_days)`；按日期精确匹配目标 OHLC。目标交易日无该股票 K 线时，标记 suspended/missing label 并剔除，不得用下一条更晚 K 线替代。标签表和训练 Dataset 必须保留 target_date、horizon_id 和 label_available_at。

### 验收

构造包含周末、法定假期、停牌和缺行情的数据，验证 T+1/T+3/T+5 target_date 精确、缺失标签正确剔除；不同 horizon 的 matrix fingerprint 和 artifact ID 必须不同。

---

## 6. P1：训练集指纹与模型 Registry 元数据完整性不足

### 代码证据

`multitarget.matrix_fingerprint()` 当前对 X、y、columns、sample_ids、training_cutoff 计算 hash；没有纳入 symbol、prediction_cutoff、source、adjust、feature_schema_version、label_schema_version、horizon 等关键元数据。

`assert_dataset()` 重新计算该指纹，但不验证 dataset.symbol 与保存时传入的 code 一致，也不验证 `source` 是否允许用于当前训练用途。

`ModelArtifactRegistry.load()` 验证 manifest 版本、model version、feature/label schema、feature columns、targets、quantiles、可选 fingerprint 和 pickle SHA-256；但没有校验 manifest 的用途、horizon、训练/预测时点、symbol 与 requested code 的关系，也没有校验依赖版本。它在无 `expected_fingerprint` 时仅按 latest 读取。

### 影响

元数据字段被修改时，当前 matrix fingerprint 可能不变；数据集来自 A 股票但调用者以 B 股票 code 保存，也缺少显式一致性校验。模型加载无法保证训练期限和预测请求属于同一个 horizon/purpose。

### 解决方案

- 将 symbol、horizon、target schema、feature schema、label schema、source snapshot refs、training_cutoff、prediction_cutoff、adjustment version 等纳入 canonical dataset fingerprint。
- `assert_dataset(dataset, expected_symbol, expected_horizon, expected_purpose)` 逐项校验。
- Manifest 的 symbol/model_type/horizon/purpose 必须与加载请求严格相同。
- 返回结构化拒绝原因，不要把所有 Registry 异常都静默压成 `None`；日志需保留 artifact_id 和失败校验项。
- 原子写入 manifest/latest pointer，并做并发写入测试。

---

## 7. P1：XGBoost 可能不是分位数回归，却被作为分位模型使用

### 代码证据

`gbdt._make_model(kind, q)` 在构建 XGBoost quantile estimator 时捕获 `TypeError`，然后回退到：

```python
xgb.XGBRegressor(objective="reg:squarederror", ...)
```

该 fallback 不使用 q，也不是 quantile objective。若启用该分支，同一目标的 P10/P25/P50/P75/P90 模型会变成五个平方误差模型，而不是五个分位数模型。

### 解决方案

- 不允许将平方误差模型静默标记为 quantile model。
- XGBoost 版本不支持 quantile objective 时，明确返回 `backend_unsupported_quantile` / unavailable，或实现可验证的替代分位数算法。
- Artifact manifest 保存 objective、alpha/quantile、backend version 和训练参数；加载时验证这些字段。
- 新增测试：逐个 q 验证模型 objective / quantile_alpha 与目标分位匹配；不支持 quantile 的版本必须 fail-closed，不能返回 15 个伪分位模型。

---

## 8. P0-02：Strict Vintage cutoff 校验仍未形成可靠门禁

### 代码证据

`multi_horizon._strict_vintage_evidence(dq, cutoff)` 已新增 `fetched_at` 校验，但当前比较条件是：

`fetched_at > cutoff + 1 day`

而且比较异常被 `except Exception: pass` 忽略。这样会出现：

- 超过 cutoff 当日的抓取时间仍可能被容许到次日；
- timezone-aware 与 timezone-naive 时间比较异常时，检查可能被直接跳过；
- 只验证 hash 字符串格式，并未从不可变快照内容重新计算 hash；
- Vendor Vintage ID 只检查非空，没有从 Vendor Registry 查询并核对 provider/dataset/symbol/hash/adjustment/published_at。

### 解决方案

- 统一使用带时区的 `prediction_at` / `training_cutoff_at`，按同一时区或 UTC 进行严格比较。
- 解析或比较失败必须 BLOCKED，禁止 `except: pass`。
- 不要将日期字符串 `cutoff + 1 day` 当作预测时点。使用实际可用时间语义，例如收盘信号的交易日收盘时点。
- 直接复用 Phase1 `_validate_source_data_pit()` / `_verify_vendor_vintage()` 的真实快照内容校验能力，避免多套标准不一致。
- 通过 Vendor Vintage Registry 验证真实 ID 和供应商记录；重新计算完整 content hash；核对复权因子版本、日历版本和 symbol。

### 验收

至少覆盖：提前/准时/晚于 cutoff、时区不同但同一瞬间、时区缺失、不可解析时间、未来发布时间、伪造 Vintage ID、篡改 snapshot content、adjustment version 不匹配。所有不确定情况都应 fail-closed。

---

## 9. P0-03：成本/市场规则证据仍不足以宣称 executable

### 代码证据

`cost_evidence_confirmed()` 已要求来源字段、佣金、最低佣金、印花税和过户费，但：

- `buy_slippage_rate` / `sell_slippage_rate` 仍非强制证据字段；
- `cost_evidence_binding()` 对未提供的字段直接 `continue`，而实际 `TradingCostConfig` 仍可能用默认滑点参与收益计算；
- `config_version` 只要求非空，没有与实际 `cfg.version` 比较；
- `effective_date` 只检查非空，没有核对该费率在交易日是否有效；
- `broker_or_account_source` 只检查非空，没有权威来源核验。

`market_rule_confirmed()` 仍主要检查 exchange/board/rule version/effective date/source 字段非空；`market_rule_matches()` 做了 board、ST 和 security_type 的部分绑定，但没有确认规则版本对交易日有效、证券代码与交易所/板块匹配，也没有核验规则中的涨跌幅参数与真正计算参数一致。

### 影响

传入一个字段非空、部分费率相等的证据对象，仍有机会使 `executable=True`，但某些成本（尤其滑点）来自未被证据覆盖的默认配置。用户看到的净收益和买卖价可能因此偏乐观或不准确。

### 解决方案

建立 `TradingCostRegistry` 和 `MarketRuleRegistry`：

- 成本完整字段：commission_rate、commission_min、stamp_tax_rate、transfer_fee_rate、buy_slippage_rate、sell_slippage_rate、fixed_order_fee、lot_size、tick_size、effective_from/to、config_version、broker/account/source reference、verification_status。
- 市场规则字段：security_code、exchange、board、ST status、listing date、price limit up/down、lot size、tick size、effective_from/to、rule_version、source reference。
- Solver 只接受已验证 Registry 返回的 immutable config，不允许 evidence 与 cfg 分离传入。
- 佣金、最低佣金、双边滑点和其他费用都必须与真实计算配置一一绑定；缺一项时 `ESTIMATE_ONLY`，不能 `executable=True`。
- 明确区分 broker_verified 与 user_configured。用户手动输入可以用于估算，但不要把“用户输入”包装成“券商已核验”。

---

## 10. P0-04：时间退出仍可为空，买入区间下界仍依赖外部规则

### 代码证据

`build_exit_plan()` 已接收 `horizon_days`、`time_exit_date`，这是有效改进。但 `status=ready` 的判断只检查 stop_loss_price、P50、P75、P90；没有检查 horizon/time_exit_date 是否存在、日期是否正确，也没有校验 time_exit_date 是否由权威交易日历推导。

`solve_buy_range()` 的 `buy_low` 仍来自调用方 `entry_rule["entry_lower_bound"]`；缺失时 `buy_low=None`。也就是说，买入上限由净收益/风险约束求解，但完整买入区间下界仍不是从模型和市场结构中自动推导的。

### 解决方案

- 必须指定 `horizon_id` 或 `horizon_days`；缺失时 exit_plan 状态不能为 ready。
- `time_exit_date` 优先由交易日历按 horizon 推导，传入日期只作显式 override，并验证与 horizon 一致。
- 交易计划应明确使用哪个目标分位作为 close 终点参考；high/low 分位代表路径极值，不得误当终点 close 价格。
- 买入区间下界需要一个可追溯的规则来源，例如模型预测分布、历史 MAE/MFE、波动率、支撑/风险预算；若无法推导，则返回 `insufficient_evidence`，不应让上层静默填入任意值。
- P75/P90 仍只是预测终点/情景价，不是“期间一定能成交”的止盈价；需由交易路径回测验证触达概率和成交顺序。

---

## 11. 下一阶段实施顺序

不建议本轮继续堆模型、增加图表或扩大 Dashboard。建议按以下顺序做增量 8：

### Gate 0：修 CI 红灯

先修复 Core pytest 的可选 ML 测试依赖声明，让三 Job 全绿。不得删掉 ML 测试；ML Integration 必须继续 370 tests 全量运行。

### Gate 1：生产多目标 Strict Dataset

先完成 Phase1 快照标签的 high/low/close 和 horizon 维度，再把新 Trainer 接入 `/models/train`。这是核心工作。fixture builder 只能留作测试/工程验证。

### Gate 2：Artifact purpose 隔离

Compare/backtest/fixture 不得写入生产 Registry。生产 runtime 只允许加载 production + Strict PIT 通过的 artifact，并要求 symbol/horizon/schema/cutoff 全部匹配。

### Gate 3：Vintage / Costs / Market Rules Registry

统一证据验证；缺少真实证据时返回 `BLOCKED` 或 `ESTIMATE_ONLY`。

### Gate 4：交易计划与路径回测

完成 T+1/T+3/T+5 对应的买入区间、卖出目标、止损、时间退出和净收益；以未来 OHLC 做实际路径回放，同一根 K 线同时触及止盈止损时使用保守假设，并计入成本。

### Gate 5：Dashboard 决策输出

最后展示当前价格、预测周期、买入区间、优先买入价、卖出区间、止损、时间退出、P10/P50/P90 净收益、最大亏损、风险收益比、可信等级与证据来源。

---

## 12. 下一轮给 Agent 的执行提示词（增量 8）

> 将以下内容整体交给 Agent。要求先修复审查中已确认的缺陷，再推进生产多目标训练闭环。不要只输出计划或报告，必须实际修改代码、执行测试并提交。

```text
# 增量 8：生产 Strict PIT 多目标训练接入 + 模型产物隔离 + CI 全绿

唯一开发基线：bbe23a1f9f030b4f79277ecad698f0893a037342
仓库：PengYanBen/quant

一、工作原则

1. 先读取当前 main 的真实代码；不要假设 Agent 上一轮报告完全正确。
2. 不得通过关闭 Strict PIT、修改测试断言、删减测试、增加 fixture 通过条件或伪造 Vendor Vintage 来制造通过结果。
3. fixture_mode=True 只允许用于 test/fixture 工程验证，不得进入生产训练 API、生产 Artifact Registry 或生产 Prediction Runtime。
4. 不要将 LightGBM/XGBoost 依赖可用等同于模型预测有效；每个分位模型必须真实使用对应 quantile objective。
5. 所有无法证明的数据必须 BLOCKED 或 ESTIMATE_ONLY。
6. 本轮先完成 CI 与生产调用链，再处理成本、规则和交易路径，不做无关 Dashboard 美化。

二、Task 1：修复 GitHub Actions Core pytest

当前 core-pytest 不安装 lightgbm，但 tests/test_multitarget_closed_loop.py 有多个测试无条件执行 LightGBM 训练，导致 Run #25 core-pytest 4 failed + 1 error。

解决方式：保留 core job 的主依赖职责；为真正依赖可选 ML 后端的测试加清晰 marker / pytest.importorskip，不能跳过纯数据集、指纹、原始 DataFrame 拒绝等不需要 ML 的测试。ML Integration 必须继续安装 requirements-prediction.txt 并跑完整 tests/，验证所有 ML 测试实际执行而不是 SKIP。

验收：Core Syntax、Core pytest、ML Integration 三个 Job 全 SUCCESS；ML Integration 全量 pytest 零失败零错误，Prediction Selftest WITH ML 零 SKIP。

三、Task 2：把生产 Phase1 标签扩展为多目标标签

检查：label_engine.py、phase1_store.py、feature_snapshot.py、phase1_training.py、strict_training_matrix.py、strict_pit_gate.py。

当前 label_engine 主要持久化 close target_price/raw_return/adjusted_return；strict_training_matrix.build_matrix_from_samples() 仍只读取 adjusted_return，生成单一 y 列表。必须扩展持久化 label schema：

- horizon_id: T+1/T+3/T+5（或仓库已存在的 horizon key，统一规范）
- anchor_date / target_date
- target_high / target_low / target_close
- 对应的 log-return 标签：log(target_high/anchor_close)、log(target_low/anchor_close)、log(target_close/anchor_close)
- label_available_at / label_status / calculation_version
- source_data_snapshot_id / price_data_version / adjustment version / calendar version

目标日期必须用权威交易日历计算，不得用 DataFrame shift(-1) 或“下一条 K 线”替代 T+N。停牌或目标交易日缺行情时，明确标记 unavailable 并剔除；不得让标签跨到更晚 K 线。

必须向后兼容或迁移旧 close-only labels，但旧标签不能被误读成三目标完整标签。

四、Task 3：实现生产 Strict MultiTarget Dataset Builder

新增/重构 build_multitarget_dataset_from_store(symbol, horizon_id, training_cutoff, prediction_cutoff, ...)：

- 从 Phase1 Store 分页读取完整 labels、feature snapshots、data snapshots 和 vendor vintage evidence。
- 按 symbol + anchor + horizon + target_date + snapshot id 精确关联。
- 使用现有 PIT Validator / Strict PIT Gate；每条样本都验证 feature availability、label maturity、snapshot content hash、Vendor Vintage、adjustment、calendar。
- 只接受经过 Gate 的 ValidatedMultiTargetDataset；数据不完整、门禁失败、标签不成熟、未来数据、复权不一致必须 BLOCKED。
- matrix fingerprint 必须包含 symbol、horizon、X、三个 y、sample ids、training_cutoff、prediction_cutoff、feature/label schema、adjust version、source snapshot/vintage refs。
- assert_dataset 必须校验有限数值、样本对齐、目标完整、symbol/horizon 一致、指纹完整。

build_dataset_from_frame(..., fixture_mode=True) 只能作为 fixture API 保留；不得被生产 service 调用。

五、Task 4：正式 /models/train 改走 3×5 生产训练路径

修改 service.train_models()：

- API 要求显式传入 training_cutoff 和 horizon_id；如支持批量 horizon，必须逐个 horizon 独立训练。
- 不得 horizon=None 把不同周期标签混为一个 y。
- 从 Store Builder 取得通过 Strict PIT Gate 的三目标数据集。
- 调用 train_and_persist_artifact，训练 high/low/close × P10/P25/P50/P75/P90 共 15 个真实分位模型。
- 训练完成必须 reload，并通过完全相同 artifact_id、matrix fingerprint、symbol、horizon、schema 校验。
- API 结果必须返回每个 symbol/horizon 的 status、artifact_id、training_cutoff、training_sample_count、excluded_count、strict_gate status 和明确失败原因。
- 旧的单目标 adjusted_return 路径不得伪装成多目标模型；如保留兼容，只能标 deprecated/legacy，不可用于主生产预测。

六、Task 5：隔离 production / backtest / fixture Artifact Registry（P0）

当前 Compare 的 fallback 使用 fixture_mode=True，调用 ModelArtifactRegistry.save()，而生产 gbdt._run() 又读取相同 Registry 的 latest.json。必须修复：

- production、backtest、fixture 三类产物必须使用不同目录和 latest pointer。
- Compare Fold 只能写入 backtest/<run_id>/<fold_id>，绝不能覆盖生产最新模型。
- fixture artifact 的 dataset_source=frame_fixture 时，生产 load 必须硬拒绝。
- 生产 Registry load 强制验证 purpose=production、strict_pit_passed=true、vendor evidence reference、symbol、horizon、model_type、feature/label schema、training cutoff。
- gbdt._run() 必须按请求 horizon 显式查找模型；禁止没有 expected horizon/cutoff 的盲目 latest 读取。
- Compare 不允许 except Exception 后无条件回退 fixture。只捕获明确的 StrictPITGateError；其余异常按失败记录。缺真实 Vendor Vintage 的历史 Fold 标记 non-strict / estimate-only，不得包装成 Strict PIT。
- latest.json 和 manifest 使用临时文件、fsync、atomic replace，并加并发写入保护。

新增回归测试：运行 Compare 后 production latest 不改变；生产 runtime 拒绝 fixture artifact；不同 horizon 不串模型；损坏或元数据不完整的 artifact fail-closed。

七、Task 6：修复 XGBoost 分位回归语义

当前 _make_model() 的 XGBoost TypeError fallback 会切到 reg:squarederror，却仍按 P10/P25/P50/P75/P90 保存。禁止这种静默退化。

- 检查实际 XGBoost 版本能力。
- 不支持 quantile objective 时明确返回 backend_unsupported_quantile，不能冒充 quantile model。
- 保存 objective/quantile_alpha/依赖版本/参数到 manifest。
- 每个 q 都测试其 objective 与 q 匹配；不支持的版本必须 fail-closed。

八、Task 7：P0-02/P0-03/P0-04 加固

P0-02：统一使用真实 prediction_at / training_cutoff_at，修复 cutoff+1day 宽松比较和 except-pass；任何时间解析/时区比较失败都必须 BLOCKED；Vendor ID 必须到 Registry 查询并核对快照 hash，不可仅凭非空字符串。

P0-03：cost evidence 必须绑定 commission rate/minimum、stamp tax、transfer fee、buy/sell slippage、fixed fee、lot size、tick size、config version 和 effective date；市场规则必须匹配证券代码、交易所、板块、ST、交易日期、涨跌停比例和规则版本。缺少滑点或版本不匹配不能 executable=True。user_configured 和 broker_verified 必须分级。

P0-04：time_exit_date 缺失时 exit_plan 不得 status=ready；根据 horizon_id 用交易日历推导时间退出。buy_low 仍需证明来源；无法从模型/风险规则推导时返回 insufficient_evidence。明确 P75/P90 是终点情景还是路径极值，不保证触达成交。

九、Task 8：必要测试

至少增加：

1. Store → Strict Gate → high/low/close labels → multi-target dataset。
2. T+1/T+3/T+5 独立标签和模型，不混周期。
3. 停牌/目标日缺 K 线时精确剔除。
4. 未来 feature/label/Vintage/adjustment/calendar 证据拒绝。
5. 正式 /models/train 真正生成 3×5 artifacts。
6. Reload 后预测，manifest 中的 symbol/horizon/cutoff 完全匹配。
7. fixture artifacts 无法进入 production Registry。
8. Compare Fold 写入隔离目录且不改变 production latest。
9. XGBoost quantile objective 不支持时拒绝。
10. Core pytest 不装 ML 仍通过（明确 SKIP ML-only tests）；ML Integration 安装依赖后这些测试实际运行。
11. 时间和成本/规则证据缺失时不返回 READY/executable。

十、交付和提交要求

- 先输出本轮实际调用链审计，再直接实施上述任务。
- 每个缺陷报告 FIXED_AND_TESTED / PARTIAL / BLOCKED / NOT_FIXED，必须列出源码位置和测试证据。
- 不允许用字符串状态、fixture 数据或底层 _fit 测试代替完整生产调用链测试。
- 运行 Core Syntax、Core pytest、Prediction Selftest WITH ML、Full pytest WITH ML。
- 确保 GitHub Actions 三 Job 全 SUCCESS。
- 更新 docs/stage2 的整改报告和数据流/模型生命周期文档。
- 测试通过、代码审查完成后再提交 main；提交后给出 commit SHA、变更清单、CI Run URL 和各 Job 结果。
- 若真实 Vendor Vintage 仍缺失，允许工程 fixture 验证模块，但生产路径必须 BLOCKED；不得宣称生产 Strict PIT 已完成。

最终验收不是“跑出了 15 个模型”，而是正式 API 能从经过验证的不可变快照训练 15 个正确的分位模型，按 T+1/T+3/T+5 分别加载预测；回测和 fixture 产物不能进入生产；并能把预测数据交给交易计划模块计算买入区间、卖出目标、止损、时间退出和扣费后的收益风险。
```

---

## 13. 最终产品验收门槛

本项目最终目标不是模型数量，而是回答：**这个周期里，什么价格买比较合理、什么价格卖比较合适、依据是什么、投入多少钱大约赚/亏多少、最大风险多大、这个判断的可信程度如何。**

在进入真实交易决策前，至少要同时满足：

1. 指定股票和 horizon 的生产 Strict PIT 多目标预测可用；
2. 训练模型和所有输入数据可追溯到不可变快照/Vendor Vintage；
3. Model Registry 只加载对应 symbol/horizon/purpose 的生产模型；
4. 预测分位数经过样本外校准或有明确未校准标识；
5. 交易规则和交易成本有与交易日匹配的证据；
6. TradePlan 明确买入区间、优先买入价、止盈、止损和时间退出；
7. 使用实际 OHLC 路径回测并扣除费用、滑点；
8. 输出净收益、最大亏损、盈亏比、最大回撤、未成交率和样本外有效性；
9. 任一关键证据缺失时返回 `BLOCKED` 或 `ESTIMATE_ONLY`，不将估算标成可执行。

**本轮结论：增量 7 的 fixture 多模型工程实现有价值，但生产训练接入、artifact 隔离、Strict PIT Vintage、交易成本和时间退出均未达到最终验收要求。下一轮应先修 CI、生产训练接线和 artifact 隔离；不要先做 Dashboard 或增加模型。**

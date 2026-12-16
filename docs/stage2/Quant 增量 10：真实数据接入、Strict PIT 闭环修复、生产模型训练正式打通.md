# Quant 增量 10：真实数据接入、Strict PIT 闭环修复、生产模型训练正式打通

## 一、项目基准

仓库：

PengYanBen/quant

当前 main 基准 SHA：

`2e7e93f422700ae678c4ad828dfa3ff814f165d9`

本任务必须从当前 GitHub main 最新提交开始。

本轮不是增加模型数量，而是修复上一轮独立代码审查发现的生产数据链路问题。

上一轮 GitHub Actions：
- Core Syntax：PASS
- Core Pytest：PASS
- ML Integration：PASS
- Prediction Selftest WITH ML：79 PASS / 0 FAIL / 0 SKIP
- Full Pytest：394 passed

以上只能证明工程测试通过，不能证明真实生产训练完成。

## 二、上一轮发现的问题及必须实施的解决方案

### P0-01：service.train_models() 固定返回 BLOCKED

文件：

`app/prediction/service.py`

当前代码即使：

`build_multitarget_dataset_from_store()` 返回 `trainable=True`

仍然直接返回：

`multitarget_store_dataset_assembly_pending`

没有执行真实模型训练。

必须解决：

当 Strict PIT Gate PASS 后，真正调用：

`train_and_persist_artifact(dataset, code, kind, purpose="production")`

实现：

1. 检查数据集。
2. 检查训练样本量和训练数据质量。
3. 训练 high、low、close 三个目标。
4. 每个目标训练 P10/P25/P50/P75/P90。
5. 生成 15 个模型。
6. 保存生产模型。
7. Reload。
8. Predict。
9. 验证输出。
10. 记录 Manifest 和完整数据来源。

如果 Gate 未通过，必须返回 BLOCKED，不能自动切换到 Fixture。

不能保留任何即使 Gate PASS 仍然固定返回 pending 的代码。

### P0-02：Store Builder 目前无法满足 Strict PIT Gate 的输入要求

文件：

`app/prediction/models/multitarget.py`

`app/prediction/strict_pit_gate.py`

当前 Store Builder 构造的数据集缺少 Gate 所要求的字段。

必须先完整理解现有 Strict PIT Gate 和 pit_validation 的接口，不能自行猜测字段，也不能为了通过验证直接将状态设置为 passed。

必须为数据集构建完整证据：

Dataset 层：

- pit_mode
- dataset_complete
- excluded_count
- training_cutoff
- prediction_cutoff
- feature_schema_version
- label_calculation_version
- matrix_fingerprint

Sample 层：

- sample_id
- sample_prediction_at
- pit_validation_status
- validation_errors
- source_data_pit_status
- source_data_available_at
- source_data_fetched_at
- feature_snapshot_available_at
- per_feature_available_at_evidence
- label_available_at
- target_date
- calendar_version_id
- calendar_fetched_at
- vendor_vintage_evidence
- source_data_snapshot_id
- feature_snapshot_id
- label_id
- adjustment_version

但这些信息必须从真实的数据库记录和验证模块取得。

禁止直接硬编码：

`pit_validation_status = "passed"`

`source_data_pit_status = "passed"`

必须通过现有 PIT 校验逻辑逐样本验证后生成状态。

必须分别报告：
- PASS 样本。
- BLOCKED 样本。
- 失败原因。
- 缺失证据。
- 时间越界原因。

### P0-03：多目标标签没有接入正式生产入口

文件：

- `app/prediction/phase1_api.py`
- `app/prediction/label_engine.py`
- `app/prediction/phase1_store.py`

现有 `/labels/build` 仍然调用：

`compute_labels()`

和：

`save_labels()`

仍然只生成旧 Close 标签。

新增的：

`compute_multitarget_labels()`

和：

`save_multitarget_labels()`

必须真正接入生产标签生成流程。

建议保留原有接口的向后兼容性，可以扩展现有入口，也可以增加明确的多目标标签入口。

真正完成：

行情读取
→ 不可变行情快照
→ 数据源证据关联
→ 多目标标签计算
→ 标签成熟状态
→ 日历版本关联
→ 复权版本关联
→ Vendor Vintage 关联
→ 多目标标签持久化

要求：

1. `_save_data_snapshot()` 返回的 Snapshot ID 必须继续向下传递。
2. Feature Snapshot 必须绑定其实际来源的 Data Snapshot。
3. MultiTarget Label 必须绑定其实际来源的 Data Snapshot。
4. 不允许仅按股票代码和日期猜测关联关系。
5. 旧 Close 标签继续保留，不能覆盖或伪装成新的三目标标签。

### P0-04：Vendor Vintage 证据关联不完整

文件：

`app/prediction/phase1_store.py`

当前 MTL_COLS 没有 provider、dataset、data_vintage_id、vendor_evidence_id 等有效关联字段。

导致 Store Builder 无法找到真正对应的 Vendor Vintage。

必须设计统一证据关联结构。

建议至少包含：

- evidence_id
- provider
- dataset
- symbol
- data_vintage_id
- vendor_published_at
- vendor_fetched_at
- source_data_available_at
- content_hash
- source
- adjustment_method
- adjustment_version
- schema_version
- verification_status
- verified_at
- evidence_uri

标签记录应保留实际关联的：

- data_snapshot_id
- vendor_evidence_id
- feature_snapshot_id
- calendar_version_id

优先使用 ID 外键或明确的关联表。

不要让 Builder 使用 `unknown`、`None` 等默认值尝试查询 Vintage。

如果找不到真实 Vendor Vintage，应明确 BLOCKED。

## 三、任务 A：建立真正可运行的行情数据采集和快照流水线

这是实现生产训练的基础。

先全面检查：

- app/prediction/data_adapter.py
- app/prediction/data_versioning.py
- app/prediction/phase1_api.py
- app/prediction/phase1_store.py
- app/prediction/feature_snapshot.py
- app/prediction/trading_calendar.py
- 当前实际行情供应商和其数据能力

重点确认供应商是否真正支持：
- 历史数据。
- 原始数据保存。
- 发布时间或可用时间。
- 数据抓取时间。
- 历史数据修订或 Vintage。
- 复权信息。
- 数据内容 Hash。

不要假设现有行情供应商的历史数据天然具备 Point-in-Time 能力。

### A1. 不可变行情快照

每次正式数据采集必须保存：

- snapshot_id
- symbol
- source
- provider
- dataset
- fetched_at
- available_at
- data_asof
- content_hash
- row_count
- date_min
- date_max
- adjustment_method
- adjustment_version
- schema_version
- vendor_evidence_id

快照创建之后不能静默覆盖。

同一个 Snapshot ID 如果内容不同，必须产生冲突错误。

### A2. 建立前向数据捕获机制

如果供应商无法提供过去的真实 Vintage：

必须建立从当前开始的前向采集机制。

例如：

每个交易日收盘后：
1. 获取真实行情。
2. 保存原始响应或标准化后的不可变数据内容。
3. 保存实际 fetched_at。
4. 保存 provider 和 source。
5. 保存 content_hash。
6. 保存 adjustment 和 schema 版本。
7. 生成 Feature Snapshot。
8. 记录实际 feature available_at。
9. 后续根据交易日历计算 T+1/T+3/T+5 标签。
10. 标签成熟后进入训练数据候选集。

注意：

不能把今天重新获取的历史行情冒充过去某天已经可用的 Vintage。

对于不具有历史可用时间证据的数据，必须标记为：

`historical_non_pit`

不能进入 Strict PIT Production。

前向采集数据在真实证据齐备、标签成熟后，才允许进入生产训练。

## 四、任务 B：修复 Feature Snapshot 和 Data Snapshot 绑定

文件：

`app/prediction/feature_snapshot.py`

当前 Feature Snapshot 使用固定的 15:00 时间作为 available_at。

必须检查这个时间是否真的代表原始数据和特征已可用的时点。

不能仅因为市场 15:00 收盘，就认为供应商数据和全部特征在 15:00 已经可用。

建议：

`feature_available_at = max(source_data_available_at, feature_computed_at)`

每个特征还应拥有独立的 available_at 证据。

必须绑定：
- feature_snapshot_id
- source_data_snapshot_id
- source_data_version
- feature_schema_version
- feature_version
- available_at
- per_feature_available_at_evidence

如果没有真实的可用时间证据，不能假定其在预测时点之前已经存在。

Feature Snapshot 查询必须精确匹配：

symbol + anchor_date + source_data_snapshot_id + feature_schema_version

不允许直接使用：

`fs = fs[0]`

作为数据关联方案。

## 五、任务 C：真正修复 Store Builder 和 Strict PIT Gate

重写或修复：

`build_multitarget_dataset_from_store()`

必须逐样本完成以下流程：

1. 获取多目标标签。
2. 获取标签对应的行情 Snapshot。
3. 获取标签对应的 Feature Snapshot。
4. 获取真实 Vendor Vintage。
5. 获取交易日历版本。
6. 获取复权版本。
7. 验证所有证据之间的关联关系。
8. 验证特征可用时间。
9. 验证供应商发布时间和实际抓取时间。
10. 验证预测时间。
11. 验证标签成熟时间。
12. 验证训练 cutoff。
13. 验证数据快照 Hash。
14. 验证 Calendar Version。
15. 验证 Adjustment Version。
16. 验证 Feature Schema 和 Label Schema。
17. 独立运行 Strict PIT Gate。

必须确保：

- X 只能包含预测时点真实可获得的特征。
- y 必须对应正确的 T+N 目标。
- 标签必须在 training_cutoff 前成熟。
- 数据源历史可用时间必须真实可验证。
- 交易日历必须是实际使用的指定版本。
- 不允许当前最新数据倒灌到历史预测时点。
- 不允许 Fixture、普通 DataFrame、手工字典绕过 Gate。

通过 Gate 后，才允许返回生产 Validated Dataset。

样本存在任何缺失或时间越界时，必须给出详细失败原因。

不能只返回笼统的：

`strict_pit_sample_failures`

### C1. 样本量限制

当前 Gate 仅检查是否存在样本，还需要增加合理的训练样本门槛。

要求：

- 设置可配置的最低训练样本数量。
- 训练样本不足时 BLOCKED。
- 不能用 1 条或少量测试记录训练生产模型。
- 检查训练数据的时间覆盖范围。
- 检查目标分布和异常值。
- 为后续滚动样本外验证保留独立数据区间。

## 六、任务 D：修复 Production Registry

文件：

`app/prediction/models/multitarget.py`

目前 `_validated=True` 和普通 receipt dict 并不足以构成可信验证凭证。

必须调整。

要求：

1. 优先采用受控构造的验证数据对象。
2. 保存时重新执行 assert_dataset。
3. 保存时重新执行 Strict PIT Gate。
4. 核验 Gate Fingerprint。
5. 核验 Matrix Fingerprint。
6. 核验 Receipt ID。
7. 核验样本数量。
8. 核验数据来源和版本。
9. 将完整验证凭证持久化。
10. 加载时重新验证 Artifact Manifest 和 Receipt。
11. 无法取得完整验证证据时，不得加载为 Production。

不能只检查：

`if not meta.get("validation_receipt")`

还要检查真正的验证状态和指纹。

如果采用签名或 HMAC 验证凭证，密钥必须来自运行环境安全配置，不能提交到 GitHub。

Manifest 必须分别记录：

- strict_gate_status = passed
- gate_version
- validation_receipt_id
- dataset_fingerprint
- matrix_fingerprint
- sample_count
- snapshot_ids
- feature_snapshot_ids
- label_ids
- vendor_evidence_ids
- calendar_version_ids
- adjustment_versions
- training_cutoff
- prediction_cutoff
- symbol
- horizon
- model_version

不要再将 gate_version 错误写入 strict_gate_status 字段。

## 七、任务 E：修复 Dataset Fingerprint

必须保证模型训练产物和所有数据证据绑定。

Fingerprint 至少包含：

- X
- y
- columns
- sample_ids
- symbol
- horizon
- training_cutoff
- prediction_cutoff
- feature_snapshot_ids
- label_ids
- data_snapshot_ids
- vendor_evidence_ids
- calendar_version_ids
- adjustment_versions
- feature_schema_version
- label_schema_version
- calculation_version
- source data version
- gate receipt ID

要求：

1. 相同数据和来源的指纹稳定。
2. 任一数据内容改变，指纹变化。
3. 任一来源 ID 改变，指纹变化。
4. 任一版本改变，指纹变化。
5. 任一时间边界改变，指纹变化。
6. 重新加载模型时能够验证对应数据集身份。

禁止仅依赖 X/Y 数值判断两个数据集是否一致。

## 八、任务 F：完善多目标标签计算质量

文件：

`app/prediction/label_engine.py`

当前多目标标签算法需要进一步严格化。

### F1. 行情 DataFrame 标准化

计算标签之前必须：

- 按日期升序排列。
- 检查重复日期。
- 检查 OHLC 是否为有限数值。
- 检查价格是否为正数。
- 检查 OHLC 之间的逻辑关系。
- 检查必要行情字段。
- 检查交易日历覆盖范围。

禁止依赖输入 DataFrame 原始行顺序计算路径。

### F2. 历史交易日历版本

`calendar_version` 不能只作为最终标签的 metadata。

必须使用实际指定的 Calendar Version 计算：

- anchor 是否是交易日。
- target_date。
- 路径起止日期。

不能用当前交易日历计算，却标记成历史版本。

### F3. 缺失行情状态

不能只凭某个交易日缺少 K 线就认定是停牌。

必须区分：

- suspended_confirmed
- missing_bar_unverified
- provider_data_gap
- delisted_confirmed
- calendar_coverage_insufficient

没有证据时使用 UNKNOWN/MISSING 状态，不要猜测。

### F4. 路径收益率与真实买入价格

当前 path_max_return/path_min_return 是以 anchor close 为基准。

必须保留参考收益，同时增加可执行买入价格语义。

至少区分：

- reference_return_from_anchor_close
- executable_return_from_next_open

如果缺少实际成交价格，则只能进行参考收益评估。

不能将 anchor 收盘价收益直接描述成真实可实现收益。

## 九、任务 G：生产训练接口正式闭环

文件：

- `app/prediction/service.py`
- `app/prediction/api.py`
- `app/prediction/models/multitarget.py`

必须修复生产训练入口：

`/api/prediction/models/train`

以及其后台任务执行流程。

Gate PASS 后必须：

1. 调用生产 Store Builder。
2. 得到 Validated Dataset。
3. 校验最低样本量。
4. 执行三目标 × 五分位模型训练。
5. 保存生产 Artifact。
6. Reload。
7. Predict。
8. 校验预测结构。
9. 校验模型与数据集的 symbol/horizon。
10. 保存最终训练记录。

生产模型产物应包含：

3 个预测目标 × 5 个分位数 = 15 个模型。

输出必须能追溯：
- 数据集 Fingerprint。
- 训练截止时间。
- 样本数量。
- Vendor Vintage。
- 模型版本。
- 各目标和分位数。
- Artifact ID。
- Reload 状态。
- Predict 状态。

如果真实证据缺失，任务可以返回 BLOCKED，但不能返回训练成功。

如果模型训练成功，必须有真实 Artifact 和 Reload/Predict 结果作为证据。

## 十、任务 H：标签和模型之间的路径风险语义

当前新增 path_max_high/path_min_low 虽然已经落库，但 Store Builder 目前没有将它们作为训练目标。

必须明确：

A. 目标日 OHLC 模型：
- 预测 T+N 目标日 High/Low/Close。

B. 持有期路径模型或策略评估：
- 评估 anchor 后到 T+N 期间的最大上涨。
- 评估最大下跌。
- 评估止盈和止损的触发情况。

不要混用两种语义。

如果本轮不新增路径极值模型，必须确保路径标签可以进入真实历史策略回测，验证不同止盈和止损方案。

不要将目标日 high/low 直接当成持有期最大上涨/最大回撤。

## 十一、任务 I：Compare 回测用途区分

上一轮报告中该项仍为 PARTIAL。

必须明确标记：

- fixture_backtest
- strict_pit_backtest

要求：

Fixture 只能验证工程流程。

Strict PIT Backtest 必须使用真实快照和 Vintage 证据。

不能因为 Fixture 回测跑通就称为真实历史回测通过。

预测误差比较和交易策略回测必须分开。

## 十二、必须新增的回归测试

至少覆盖以下内容。

### 数据接入测试

- `/labels/build` 能够生成多目标标签。
- 多目标标签正确落库。
- Data Snapshot ID 与标签绑定。
- Feature Snapshot ID 与数据版本绑定。
- Vendor Evidence ID 与 Snapshot 绑定。
- 重复采集不会破坏旧快照。
- 内容变化能够识别新版本。

### 标签测试

- T+1/T+3/T+5 日期正确。
- 真实指定 Calendar Version 生效。
- OHLC 缺失被拒绝。
- OHLC 非法关系被拒绝。
- 日期乱序能正确处理。
- 重复日期能正确处理。
- 缺失 K 线不会无证据判定为停牌。
- path_max_high/path_min_low 计算正确。
- 可执行收益和参考收益区分正确。

### Strict PIT 测试

- Store Builder 完整证据输入可以通过 Gate。
- 缺少 Vendor Vintage 必须 BLOCKED。
- fetched_at 超出 prediction_at 必须拒绝。
- published_at 超出 prediction_at 必须拒绝。
- feature available_at 超出 prediction_at 必须拒绝。
- 任一特征缺少 available_at 必须拒绝。
- label_available_at 超出 training_cutoff 必须拒绝。
- Snapshot Hash 被篡改必须拒绝。
- symbol 不匹配必须拒绝。
- source_data_version 不一致必须拒绝。
- Calendar Version 不一致必须拒绝。
- Adjustment Version 不一致必须拒绝。
- 样本数量不足必须 BLOCKED。

### Registry 测试

- 普通 dict 不能保存为 Production。
- 修改 X/Y 后无法通过 Matrix Fingerprint。
- 修改 provenance 后无法通过 Gate。
- 篡改 Receipt 必须拒绝。
- 修改 Manifest 必须拒绝。
- fixture Artifact 无法加载为 Production。
- 加载 Production Artifact 时重新验证验证凭证。
- strict_gate_status 必须正确记录 PASS 状态。

### 生产训练测试

- 无真实标签时 BLOCKED。
- 有标签无真实 Vintage 时 BLOCKED。
- Gate 失败时不生成生产 Artifact。
- Gate PASS 后真实训练函数被调用。
- 训练后生成 15 个模型。
- 保存成功。
- Reload 成功。
- Predict 成功。
- Predict 失败时训练结果不能标记为完整成功。
- `/models/train` 后台任务能返回明确状态和原因。

可以用明确标注为测试用途的合成证据验证 Gate PASS 的工程流程，但绝不能声称这是真实生产数据通过。

## 十三、开发边界及数据真实性要求

本轮不允许：

1. 使用 fixture 填充真实生产数据。
2. 把当前最新行情冒充历史 Vintage。
3. 伪造 provider_published_at。
4. 把 fetched_at 回填成过去日期。
5. 通过硬编码 passed 绕过 Strict PIT。
6. 删除旧功能或旧标签。
7. 静默吞掉数据保存错误。
8. 宽泛捕获异常后自动切换到 Fixture。
9. 使用少量样本假装模型具备训练能力。
10. 仅修改测试预期来获取通过结果。

如果当前供应商确实没有真实历史 Vintage：

必须保留 BLOCKED，并建立真实的前向采集机制。

不能通过人为制造时间戳来获得 Strict PIT PASS。

## 十四、验证和 Git 交付

最终必须执行：

1. Core Syntax Check。
2. Core Selftest。
3. Core Pytest。
4. Prediction Selftest WITH ML。
5. Full Pytest WITH ML。
6. 多目标标签生产入口集成测试。
7. Strict PIT Gate PASS/BLOCKED 双向测试。
8. Production Registry 测试。
9. 生产 API 训练、保存、Reload、Predict 集成测试。
10. GitHub Actions 全部 Job。

必须在提交前检查工作区和 Git 状态。

提交后核验：
- 本地 HEAD。
- GitHub origin main。
- Commit SHA。
- GitHub Actions Run URL。
- 所有 Job 结果。

三方 SHA 不一致时不能声称已经完成交付。

## 十五、最终交付报告格式

按以下项目逐项报告：

| 任务 | 状态 | 实际证据 |
|---|---|---|
| 多目标标签生产入口 | FIXED / PARTIAL / BLOCKED | 实际 API 调用与入库记录 |
| Data Snapshot 绑定 | FIXED / PARTIAL / BLOCKED | Snapshot ID 和 Hash |
| Feature Snapshot 绑定 | FIXED / PARTIAL / BLOCKED | Feature 与数据版本关联 |
| Vendor Vintage | FIXED / PARTIAL / BLOCKED | 真实 evidence ID |
| Store Builder | FIXED / PARTIAL / BLOCKED | 实际输入和输出 |
| Strict PIT Gate | FIXED / PARTIAL / BLOCKED | PASS / BLOCKED 及原因 |
| Production Registry | FIXED / PARTIAL / BLOCKED | save/reload 验证 |
| Dataset Fingerprint | FIXED / PARTIAL / BLOCKED | provenance 篡改测试 |
| 生产训练入口 | FIXED / PARTIAL / BLOCKED | 实际训练函数调用 |
| 15 个模型 | FIXED / PARTIAL / BLOCKED | Artifact ID 和数量 |
| Reload / Predict | FIXED / PARTIAL / BLOCKED | 实际执行结果 |
| Compare | FIXED / PARTIAL / BLOCKED | fixture / strict PIT 区分 |

必须报告：

- 最终 Commit SHA。
- 修改文件数量。
- 新增测试数量。
- 全量测试结果。
- GitHub Actions Run URL。
- 实际数据供应商。
- 真实数据快照数量。
- 真实 Vendor Vintage 数量。
- Strict PIT PASS 样本数量。
- Strict PIT BLOCKED 样本数量。
- 真实生产训练样本数量。
- 生产模型产物数量。
- 每个模型是否成功 Reload 和 Predict。
- 尚未完成的问题和具体阻塞原因。

特别要求：

**必须区分以下四个结果：**

1. 工程单元测试通过。
2. Fixture 集成测试通过。
3. 真实 Strict PIT 数据通过。
4. 真实生产模型训练和预测完成。

不能把前三者混合成一个“全部完成”。

本轮最重要的目标是让真实数据有一条正确、可追溯、可验证、可以最终生成生产模型的完整通路。不要为了完成任务而制造虚假的生产 PASS。
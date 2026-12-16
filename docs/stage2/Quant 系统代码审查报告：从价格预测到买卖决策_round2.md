一、独立代码审查结果
CI 已通过
 核心训练链仍未闭环

GitHub Actions Run #24 的三个 Job 均成功：
Job	实际结果
core-syntax-and-selftest	SUCCESS
core-pytest	SUCCESS
ml-integration	SUCCESS
尤其是 ml-integration 的实际步骤包括：
- 安装 Core + ML 依赖
- 运行 Prediction Selftest WITH ML
- 运行 Full pytest WITH ML
这次比上一轮更有说服力，因为 Full pytest WITH ML 不再是跳过状态。

CI 地址：GitHub Actions Run #24。

不过，实际代码还存在以下问题。
二、发现的遗留问题
P0-01：训练模型仍然没有真正进入生产预测链
未解决，最高优先级
我重新检查了以下文件：
- app/prediction/strict_training_matrix.py
- app/prediction/models/machine_learning/gbdt.py
- app/prediction/backtest/compare.py
- app/prediction/service.py
发现三个关键问题。

问题 1：Strict Training Matrix 仍然只有一个训练目标。

strict_training_matrix.py 第 83–89 行仍然只构建：
label_values = {"adjusted_return": float(yv)}


也就是说，当前 Strict 训练数据并没有构建 high、low、close 三个目标。

问题 2：GBDT 虽然执行了训练，但没有返回真正训练好的模型。

gbdt.py 第 166–184 行：
model.fit(Xa, ya)return {    "available": True,    "trained": True,    "n_train": int(Xa.shape[0]),    "columns": matrix.get("columns"),    "matrix_fingerprint": matrix.get("matrix_fingerprint"),    "schema": "strict_matrix_v1",    "code": code}


这里存在非常关键的问题：
- model.fit() 确实执行了。
- 但是训练完成的 model 没有返回。
- 没有保存模型对象。
- 没有生成可供预测引擎调用的模型产物。
因此，train_and_persist() 目前的名字容易让人误以为模型已经持久化，但实际上它调用的 _train_matrix() 返回的仍然是元数据字典。

问题 3：Compare 仍然使用旧的训练入口。

compare.py 第 76 行仍然是：
_m = _gbdt.fit_models(sub, _kind)


这里的 sub 是 DataFrame。

但 gbdt.py 第 139–147 行已经明确拒绝原始 DataFrame，只允许通过 Strict PIT Gate 的训练矩阵。

因此，Compare 的 GBDT Fold 训练仍然无法正常闭环。

我的判断：P0-01 仍然是 NOT_FIXED，而不是 PARTIAL 意义上的生产训练链已基本接通。

这轮真正完成的是 training_cutoff 参数透传和严格训练入口调用，并没有完成模型生命周期。
P0-04：卖出决策有了，但时间退出没有真正接入
部分完成
formulas.py 已经新增 build_exit_plan()，能够输出：
- P75 止盈目标
- P90 止盈目标
- P50 优先卖出参考价
- 止损价格
- 保本卖出价格
这是有效进展。

但我发现一个细节：

函数定义已经有：
def build_exit_plan(    buy_price,    quantiles,    shares,    cfg,    stop_ref,    horizon_days=None,    time_exit_date=None):


然而在第 700 行，实际调用是：
build_exit_plan(    buy_high,    {"p50": p50, "p75": p75, "p90": p90},    n,    cfg,    st2["stop_ref"])


没有传入 horizon_days 和 time_exit_date。

所以目前：
- horizon_days 为空。
- time_exit_date 为空。
- 没有形成完整的持仓期限退出规则。
另外，P75/P90 是预测终点情景价格，不是持有期间的最高价。代码已经注明这一点，这是正确的，但还不能把它们当成已经验证过的止盈成交价。

建议：P0-04 暂时标记为 PARTIAL，不要直接标 FULL。
P0-03：成本与市场规则证据依然可以不完整
部分完成
这一轮确实新增了证据与计算配置的绑定校验，但还没有完成权威证据验证。

我看到几个具体问题：
1. cost_evidence_confirmed() 没有强制检查 broker_or_account_source。
2. commission_min 和买卖滑点不是强制证据字段。
3. market_rule_matches() 没有验证交易所、规则版本与交易日期的真实适用性。
4. st_status 为空时不会拒绝，即使实际计算使用了 is_st。
5. data_source="manual" 这样的来源描述本身不能证明市场规则真实。
因此，当前只能证明部分传入的证据与计算参数一致，不能证明证据来自真实有效的券商或交易所规则。
P0-02：Vintage 内容检查有所加强，但仍然不是 Strict PIT 证据闭环
部分完成
multi_horizon.py 第 184–226 行已经增加：
- SHA-256 长度和格式检查
- fetched_at 时间解析
- Vendor Vintage ID 非空检查
- vendor_published_at 时间解析
- 发布时间不得晚于抓取时间
但仍缺少几个决定性验证：
检查项目	当前情况
Hash 是否由真实快照内容计算	未验证
Vintage ID 是否真实存在	未验证
抓取时间是否不晚于预测截止时间	未验证
行情内容是否超出预测截止时间	未验证
复权因子版本是否真实有效	未验证
快照是否不可变	未完成
尤其是当前 _strict_vintage_evidence(dq) 没有接收 training_cutoff 或预测时点参数，无法独立验证抓取时间是否符合该时点的 PIT 要求。

因此仍然不能宣称 Strict Vintage 已经完成。
三、下一阶段应该怎么做
我建议不要同时开发很多新算法，也不要继续增加 Dashboard 展示功能。

下一轮应该集中完成：
增量 7：Strict PIT 多目标模型训练闭环
P0-01 核心任务
1. Strict Dataset 重构
   
   统一构建 high、low、close 三个标签，分别关联历史样本、特征快照、目标日期、复权信息和 PIT 证据。
2. 15 个分位模型训练
   
   high、low、close × P10、P25、P50、P75、P90。必须保证标签定义、特征列、样本和预测时点一致。
3. 真实模型持久化
   
   保存模型对象、特征 Schema、模型版本、矩阵指纹、训练截止时间、训练样本数、依赖版本。
4. 模型 Reload
   
   重启系统后可以通过 Model Registry 找到并加载模型，重新校验模型产物完整性。
5. Prediction Runtime 接通
   
   预测服务只能加载通过 Strict PIT 验证并成功持久化的模型，不允许临时退回原始 DataFrame 训练。
6. Compare Fold 独立训练
   
   每个 Fold 必须使用自己的 Strict Dataset 和训练截止时间，禁止使用未来数据。
7. 完整验收
   
   从真实或明确标记的测试快照开始，执行数据构建、PIT Gate、15 个模型训练、持久化、重载、预测和 Compare。

四、给 Agent 的下一轮执行提示词
# 增量 7：Strict PIT 多目标模型训练与生产预测闭环

## 一、项目目标

以当前 GitHub main 提交 `fd2ce259a40a576e07410881af351f55463ede61` 为唯一开发基线。

本轮核心任务：完成 P0-01 Strict PIT 多目标模型训练、持久化、Reload、Prediction Runtime 和 Compare Fold 的完整闭环。

最终目的不是增加模型数量，而是让系统真正能够利用经过 Strict PIT 验证的数据训练模型，并将预测结果交给交易决策系统，计算合理买入价格、卖出价格、预期净收益和潜在亏损。

## 二、必须先做代码审计

先检查以下真实代码：

- app/prediction/strict_training_matrix.py
- app/prediction/phase1_training.py
- app/prediction/strict_pit_gate.py
- app/prediction/models/machine_learning/gbdt.py
- app/prediction/models/persistence.py
- app/prediction/models/runner.py
- app/prediction/service.py
- app/prediction/api.py
- app/prediction/backtest/compare.py

检查现有训练、预测、模型存储和 Compare 调用链。

禁止仅根据文档判断现状。

## 三、实现统一多目标 Strict Training Dataset

将当前单一 adjusted_return 标签扩展为统一的多目标训练结构。

至少支持：

- high
- low
- close

每个目标需要具有：

- P10
- P25
- P50
- P75
- P90

必须明确标签语义，区分价格、收益率和持有期间路径极值。

不能把 adjusted_return 直接当成 high/low/close 价格标签。

所有标签必须有明确的：

- symbol
- feature_snapshot_id
- label_id
- target_date
- horizon
- adjustment_version
- calculation_version
- training_cutoff
- prediction_cutoff

如果现有历史数据不能满足要求，明确返回不可训练原因，不允许补造数据。

## 四、完成 Strict PIT Gate

所有模型训练只能接收经过 Strict PIT Gate 的 ValidatedTrainingDataset。

必须验证：

1. Feature Snapshot 在预测时点之前可用。
2. Label 在训练截止时间之前已经成熟。
3. 标签目标日期没有超出训练截止时间。
4. 特征和标签能够精确关联。
5. 不存在重复样本。
6. 不存在未来数据泄漏。
7. 复权口径一致。
8. 样本指纹能够重新计算并验证。

禁止原始 DataFrame 直接进入正式训练。

禁止通过关闭 Gate、降低校验条件、伪造 Vintage 或修改测试来通过验收。

## 五、完成 15 个模型的训练与持久化

实现明确的 MultiTargetQuantileTrainer。

训练结果必须真正保存训练好的模型对象，而不是只返回 available、trained、n_train 等元数据。

每个模型需要保存：

- model_artifact_id
- symbol
- model_type
- target
- quantile
- training_cutoff
- prediction_cutoff
- matrix_fingerprint
- feature_schema_version
- label_schema_version
- model_version
- training_sample_count
- dependency_versions
- created_at

必须实现：

- train
- save
- load
- predict
- validate_artifact

保存成功后，必须重新加载模型并完成一次预测，不能只测试 pickle 文件存在。

## 六、打通 Prediction Runtime

修改正式预测调用链：

Prediction Request
→ Model Registry
→ Artifact Validation
→ Model Reload
→ Feature Schema Validation
→ Multi-Target Prediction
→ Quantile Validation
→ Prediction Result

预测服务禁止临时调用原始 DataFrame 训练。

模型不存在、版本不匹配、Schema 不匹配或模型产物损坏时，必须返回明确的 unavailable / blocked 状态。

不得自动回退到未经过 Strict PIT 的训练路径。

## 七、修复 Compare Fold

当前 compare.py 仍然将原始 DataFrame 传给 fit_models。

必须改为每一个 Fold 独立构建 Strict Training Dataset。

每个 Fold 必须记录：

- fold_id
- training_cutoff
- validation_start
- validation_end
- matrix_fingerprint
- training_sample_count
- excluded_sample_count
- strict_gate_status
- model_artifact_id

禁止不同 Fold 共用未来训练样本。

训练失败时不得伪装为成功，也不得静默使用未来模型。

## 八、训练截止时间接口

`/models/train` 必须在 API 层强制要求有效 training_cutoff。

不仅检查 YYYY-MM-DD 格式，还必须检查真实日期有效性。

缺少 training_cutoff 应返回明确的 HTTP 400，而不是先接受后台任务再失败。

同时确保训练任务的参数、去重键和最终模型元数据都保留 training_cutoff。

## 九、必须新增的测试

至少包括：

1. 三目标标签完整性。
2. 每目标五个分位数。
3. 原始 DataFrame 训练拒绝。
4. 未来标签拒绝。
5. 未来特征拒绝。
6. 复权版本不一致拒绝。
7. 重复样本拒绝。
8. 矩阵指纹篡改拒绝。
9. 真实模型对象训练成功。
10. 模型持久化成功。
11. 重启后模型 Reload 成功。
12. Reload 后预测结果有效。
13. 模型产物损坏拒绝。
14. 特征 Schema 不匹配拒绝。
15. training_cutoff 缺失时 API 返回 400。
16. Compare 每个 Fold 使用独立 Strict Dataset。
17. Compare 不会调用原始 DataFrame 训练入口。
18. 训练数据不足时正确 BLOCKED。

测试必须覆盖真实调用链，不能只直接测试 `_fit()` 等底层训练原语。

## 十、交付要求

完成后：

1. 输出代码审计报告。
2. 输出实际修改文件清单。
3. 输出数据流和模型生命周期说明。
4. 输出新增测试及其验证结果。
5. 运行 Core pytest。
6. 运行 Prediction Selftest WITH ML。
7. 运行 Full pytest WITH ML。
8. 检查是否存在 Strict PIT 绕过路径。
9. 更新 docs/stage2/整改报告。
10. 只有全部测试完成后才能提交 GitHub main。

如有无法完成的功能，必须标记 PARTIAL / BLOCKED，不允许虚报 FULL。

最终必须展示一个完整示例：从 Strict Dataset 构建开始，经过 Gate、训练、模型保存、Reload、预测，得到 high/low/close 三目标五分位结果。

注意：如果真实 Vintage 数据暂时不足，可以使用明确标记的测试夹具验证工程链路，但不能将测试夹具冒充真实供应商 Vintage，也不能因此声称生产 Strict PIT 已通过。

本轮完成标准：模型生命周期真正闭环，而不只是训练函数执行成功。
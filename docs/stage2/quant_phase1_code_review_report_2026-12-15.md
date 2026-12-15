# Quant Phase 1 代码审查报告

**审查对象：** `PengYanBen/quant`  
**审查基准：** `main` / `366945a44a791eb7c642c9e14fbae2bb6c135b3c`  
**审查日期：** 2026-12-15  
**审查范围：** Phase 1 新增代码、关键旧模块、测试、实施报告及买入决策数学规格  
**审查目的：** 从最终交易决策目标出发，判断系统能否可靠回答：在 T+1/T+2/T+3/T+5/T+10/T+20 周期内，什么价格买入、什么价格卖出、净收益大概多少、风险多大、依据是什么。

---

## 1. 审查结论

### 总体结论：Phase 1 不建议直接验收为“严格 PIT 已完成”，暂不建议启动 Phase 2 正式模型训练

Phase 1 的工程骨架已经建立：六周期标签、特征快照、SQLite 存储、API、PIT 校验原语和买入决策数学函数均已加入；GitHub Actions 对该提交的三个 Job 均为成功。

但代码审查发现，**当前 Strict PIT 门禁存在标签未来信息泄漏路径**。此外，数据版本只是弱标识，不是内容级指纹；交易日历权威性没有进入 Phase 1 的 Strict PIT 综合校验；买入区间函数把止损价误作买入区间下沿。这些问题会影响后续模型训练、历史验证和最终买卖价判断。

因此建议：

1. 先完成本报告 P0 问题整改。
2. 增加历史时点训练集构造器和 PIT 泄漏对照测试。
3. 重新审查 Phase 1。
4. 通过后再进入 Phase 2，但 Phase 2 必须以“按历史时点构造训练样本”为前置条件，而不是直接读取所有 `mature` 标签。

**132 passed 和 CI 全绿是工程质量信号，不代表预测有效，也不代表严格 PIT 正确。**

### GitHub 核验

- Phase 1 Commit：[`366945a44a791eb7c642c9e14fbae2bb6c135b3c`](https://github.com/PengYanBen/quant/commit/366945a44a791eb7c642c9e14fbae2bb6c135b3c)
- Push CI Run：[`49536897909`](https://github.com/PengYanBen/quant/actions/runs/49536897909)
- CI Job：`core-pytest`、`core-syntax-and-selftest`、`ml-integration` 均为 success。
- 提交报告称全量 pytest 132 passed；CI 绿灯已核验，但不能替代对未覆盖时间边界的测试。

---

## 2. P0：必须先修复的问题

### P0-1：Strict PIT 没有检查标签的真实可用时间，存在未来标签泄漏

**涉及文件**

- `app/prediction/pit_validation.py`
- `app/prediction/label_engine.py`
- `app/prediction/phase1_api.py`
- `tests/test_phase1_api.py`
- `tests/test_phase1_pit_validation.py`

**代码事实**

`select_training_labels()` 目前只筛选：

```python
label_status == "mature"
```

`strict_pit_eligible()` 检查特征的 `available_at`，但没有检查每条训练标签的 `label_available_at` 是否早于训练截止时间 `prediction_cutoff`。

`label_engine.compute_labels()` 的成熟状态，是依据目标日是否已经到达以及目标行情是否存在来决定的。这个状态表达“现在是否成熟”，不等于“在某个历史训练时点是否已经成熟”。

**风险示例**

- 历史模型训练截止日：2026-12-01。
- 某条 T+5 标签目标日：2026-12-08。
- 今天已经是 2026-12-15，T+5 标签状态为 `mature`。
- 但在 2026-12-01，T+5 的实际收益尚不可知。

当前门禁可能因为该标签现在是 `mature` 而放行它进入 2026-12-01 的历史训练集。这会把未来收益泄漏进历史训练或验证，导致回测指标虚高。

**现有测试缺陷**

`tests/test_phase1_api.py` 的 PIT happy path 使用历史 anchor/cutoff，却在之后的行情已经存在时，断言 Strict PIT 合格。测试没有要求 `label_available_at <= prediction_cutoff`，因此没有发现上述问题。

**整改方案**

新增统一的历史训练样本构造接口，例如：

```python
build_training_samples(
    prediction_cutoff,
    horizon,
    feature_version,
    mode="strict_point_in_time",
)
```

每条样本必须同时满足：

```text
feature_available_at <= prediction_cutoff
label_available_at <= prediction_cutoff
label_status == mature
feature_version == expected_feature_version
calendar_is_authoritative == true
data_version_evidence_is_sufficient == true
```

注意：

- `prediction_cutoff` 应表示训练模型时点，而不是样本 anchor 日期。
- 训练样本的 anchor 可以早于 cutoff。
- 该样本的目标日期及标签实际可用时间必须不晚于 cutoff。
- 对六个周期分别执行成熟性判断。
- `unavailable`、`pending`、`invalid` 均不得进入训练。
- 不能仅在 API 展示层过滤，必须在训练数据 repository/loader 层强制执行。

**必须新增测试**

1. anchor=12月1日、T+5 标签12月8日成熟、训练 cutoff=12月1日：必须拒绝。
2. 同一标签训练 cutoff=12月9日：满足其他条件时才允许。
3. T+1 已成熟但 T+20 未成熟：T+1 可用，T+20 不可用。
4. 当前日期已经过去，不得自动使历史 cutoff 之前尚未成熟的标签变得可训练。
5. 使用未来标签训练后，测试必须明确失败，而非只验证筛选函数返回值。

**验收标准：** 任何训练样本都能证明其特征和标签在该次模型训练时点真实可用。

---

### P0-2：`price_data_version` 不是内容指纹，数据修订可能被错误识别为同一版本

**涉及文件**

- `app/prediction/label_engine.py`
- `app/prediction/feature_snapshot.py`
- `app/prediction/phase1_store.py`
- `app/prediction/phase1_api.py`

**代码事实**

当前版本由以下信息拼接：

```text
data_asof | source | adjust
```

例如：

```text
2026-12-10|eastmoney|qfq
```

它没有对实际 OHLCV 数据内容计算 hash。`data_snapshot_metadata.fingerprint` 保存的也是这个版本字符串，并非内容级 fingerprint。

**风险**

如果供应商修订了历史 K 线，但 `data_asof/source/adjust` 没有变化：

- 新旧行情内容不同；
- `price_data_version` 仍然相同；
- 标签唯一键仍然相同；
- `INSERT OR IGNORE` 会保留旧标签；
- 新计算结果可能无法更新旧记录；
- 历史特征和收益标签不能准确复现。

这会直接污染模型训练数据和 OOS 验证。

**整改方案**

将版本拆分为两个概念：

1. `source_version`：供应商、接口、复权方式、抓取时间、供应商更新时间等来源元数据。
2. `content_hash`：对规范化后的行情内容计算 SHA-256。

建议 hash 输入至少包括：

```text
symbol
date
open
high
low
close
volume
amount
pct_chg
adjust
source
```

明确浮点数精度和排序规则，保证相同内容得到稳定 hash。

`data_snapshot_metadata` 应记录：

- symbol
- source
- adjust
- data_asof
- fetched_at
- content_hash
- row_count
- date_min/date_max
- schema_version

标签和特征快照的唯一键应引用明确的内容版本。

**验收标准：**

- 同一数据内容重复抓取，hash 相同。
- 任意历史价格修订，hash 改变。
- hash 改变后可以产生新标签/新快照，不覆盖旧版本。
- 历史预测能查到它使用的确切行情版本。

---

## 3. P1：高优先级问题

### P1-1：交易日历权威性没有进入 Phase 1 Strict PIT 综合门禁

**涉及文件**

- `app/prediction/trading_calendar.py`
- `app/prediction/label_engine.py`
- `app/prediction/pit_validation.py`
- `app/prediction/phase1_api.py`
- `app/prediction/phase1_store.py`

**代码事实**

旧交易日历在无法获取 AkShare 日历时，会退化为 `fallback_weekday`，即周一至周五，不含法定节假日。该来源在 `trading_calendar.py` 中被标记为非权威。

但是 Phase 1 的 `strict_pit_eligible()` 没有检查：

- calendar source；
- authoritative；
- coverage_start/coverage_end；
- 目标日期是否在日历覆盖范围内；
- 标签使用的 calendar version 是否真实存在于版本表。

`calendar_versions` 表已创建，但本轮标签构建/API 流程没有形成完整的“保存版本元数据并在 Strict PIT 时核验”的闭环。

**风险**

如果回退到工作日近似日历，春节、国庆等休市日可能被错误地当成交易日。T+N 目标日会错位，标签收益周期也会错位。即使日历不可信，当前 Phase 1 PIT 门禁仍可能放行。

**整改方案**

- 标签构建时保存完整 calendar metadata。
- 每条标签记录 calendar version。
- Strict PIT 校验必须确认版本存在、authoritative=true、覆盖目标日期。
- `fallback_weekday` 只能用于非严格预览，不得通过 Strict PIT。
- 日历来源缺失、覆盖不足、版本无法追溯时返回 `ineligible`，并说明原因。

**验收标准：** 使用 fallback weekday 日历生成的样本，Strict PIT 必须失败。

---

### P1-2：API 允许客户端传入 `today`，可人为改变标签成熟状态

**涉及文件**

- `app/prediction/phase1_api.py`
- `app/prediction/label_engine.py`

**代码事实**

`LabelBuildReq` 暴露 `today` 字段，API 将它传给 `compute_labels()`。这原本适合测试注入，但不应成为普通生产 API 可控的成熟时间依据。

**风险**

客户端可以传入未来日期，使历史标签被标记为 `mature`。即使后续 P0-1 修复，若训练数据构造仍信任这个状态，也会造成错误。

**整改方案**

- 生产 API 删除 `today` 入参，或仅允许内部测试依赖注入。
- 生产成熟度以可信系统时间、行情数据实际可用时间和数据版本为依据。
- 明确区分 `target_date`、`data_asof`、`label_available_at`、`computed_at`。
- `mature` 只表示标签结果已具备可用证据，不代表它对所有历史训练 cutoff 都可用。
- 历史回放必须按各自 cutoff 再做一次时间过滤。

---

### P1-3：`buy_low` 被错误设置为 `stop_ref`，买入区间语义不成立

**涉及文件**

- `app/prediction/decision/formulas.py`
- `docs/BUY_DECISION_ENGINE_SPEC.md`
- `tests/test_buy_decision_math.py`

**代码事实**

`solve_buy_range()` 当前返回：

```python
"buy_low": round(st["stop_ref"], 4)
```

但 `stop_ref` 是买入之后用于风险控制的止损参考价，不是买入区间的最低买入价格。

**风险**

系统可能把止损价显示成“合理买入区间下沿”。这会混淆两个完全不同的交易概念：

- 买入区间：什么价格范围内开仓，预期收益和风险约束仍成立。
- 止损价：开仓后价格不利时，什么位置触发退出。

用户可能因此误解买入区间和止损区间。

**整改方案**

重新定义：

- `buy_low`：由入场策略、预测分布、价格结构、流动性和可执行性约束共同求出的入场下界。
- `buy_high`：满足净收益、最大亏损和净 RR 等约束的最高买价。
- `stop_ref`：独立风险退出参考价。
- `target_price_p10/p50/p90`：持有期终点价格情景，不能充当止损价。

如果暂时无法计算可信的 `buy_low`，应返回：

```json
{
  "buy_low": null,
  "buy_high": 100.0,
  "decision_status": "partial_or_na",
  "reason": "entry_lower_bound_not_established"
}
```

不要用止损价填充买入区间下沿。

**验收标准：** 单元测试必须证明 `buy_low` 与 `stop_ref` 是两个独立计算结果，且不允许仅因测试数据而恰好相等就认定逻辑正确。

---

### P1-4：买入决策数学没有完整纳入真实交易单位和费用规则

**涉及文件**

- `app/prediction/decision/formulas.py`
- `docs/BUY_DECISION_ENGINE_SPEC.md`

**代码事实**

当前费用函数按单价计算：

- 买入佣金；
- 卖出佣金；
- 卖出印花税；
- 买入侧过户费；
- 双边滑点；
- 固定费用字段。

但没有完整建模：

- 委托股数/成交股数；
- A 股买入最小交易单位及不同证券类型规则；
- 券商佣金最低收费；
- 固定费用如何按订单而非每股计入；
- 买入/卖出两侧实际适用的过户费规则；
- 涨跌停、停牌、流动性不足导致的无法成交或部分成交。

**风险**

净收益、净亏损、净 RR 可能与真实账户结果不一致。尤其是小额交易，最低佣金可能使实际成本率明显高于单纯按比例计算的结果。

**整改方案**

建立可版本化的 `TradingCostConfig` / `TradingRulesConfig`：

- 按市场、证券类型、交易日期配置。
- 佣金比例 + 最低收费。
- 买卖两侧费用分开计算。
- 股数、手数、订单金额进入计算。
- 费用规则必须有来源、有效日期和版本。
- 成交约束单独计算，不要把“理论可卖出价”当作“必然可成交价”。

默认参数只能作为可见的估算假设，必须在结果里显示，不得伪装成用户券商的真实费率。

---

### P1-5：`solve_buy_range()` 接收 P10，却没有使用 P10；悲观情景没有进入约束求解

**涉及文件**

- `app/prediction/decision/formulas.py`
- `tests/test_buy_decision_math.py`

**代码事实**

`solve_buy_range(p0, p50, p10, ...)` 接收 `p10`，但函数体没有使用该参数。

**风险**

当前函数只以 P50 计算最高买入价和正常情景净收益。它没有在同一个结果里评估悲观终点情景的净收益/亏损，也没有把 P10 的压力结果明确呈现给决策层。

P10 不能作为止损价，但它应当作为持有期终点的悲观情景之一，供压力测试和风险展示。

**整改方案**

返回彼此独立的情景结果：

- `bearish`: P10/P25 终点价格、净收益率、净盈亏金额。
- `base`: P50 终点价格、净收益率、净盈亏金额。
- `bullish`: P75/P90 终点价格、净收益率、净盈亏金额。

同时单独返回 MAE/持有期间路径风险/止损情景。

P10 不能直接生成止损价，也不能把终点 P10 误称为持有期间最低价。

---

### P1-6：`available_at` 只有日期，没有明确市场时点

**涉及文件**

- `app/prediction/feature_snapshot.py`
- `app/prediction/pit_validation.py`
- `app/prediction/phase1_api.py`

**代码事实**

价格/技术特征的 `available_at` 当前写为 `anchor_date`，PIT 比较也按日期字符串比较。

**风险**

日期相等不代表信息在预测时点已经可用。例如：

- 当日收盘前生成预测；
- 当日收盘后才能计算的 MA、RSI、收盘价特征；
- 两者都只记为同一个日期。

如果不区分时刻，可能把收盘后才知道的特征用于收盘前预测。

**整改方案**

统一改为带时区的时间戳：

- `event_time`
- `available_at`
- `computed_at`
- `prediction_cutoff`

对于日线收盘特征，明确使用“交易日收盘后可用”的时间规则。若系统只支持收盘后预测，应在 API 和文档中明确限制，不要让调用者传入盘中 cutoff 后仍通过 PIT。

---

## 4. P2：中优先级问题与优化建议

### P2-1：`save_labels()` 返回值不是实际新增/更新数量

当前循环对每条输入标签调用 `save_label()`，无论数据库是否因 `INSERT OR IGNORE` 忽略，都递增计数。因此 API 的 `count` 可能表示“尝试写入数”，而不是实际新增数。

**建议：** 区分 `input_count / inserted_count / reused_count / updated_count / rejected_count`，避免误导用户。

### P2-2：Feature Snapshot 允许外部随意传入 `feature_version`

API 的 `feature_version` 可由请求体传入，但 `feature_schema_version` 仍来自代码中的 `FEATURE_SCHEMA_VERSION`。两者可能出现不一致。

**建议：** 生产环境的 feature version 应由代码/配置注册表产生；调用者只能选择已注册版本，不能任意给当前特征向量贴上一个新版本号。

### P2-3：买入区间使用固定 300 点网格和 `cap * 0.5` 搜索下界

这不是严格约束求解，可能遗漏搜索区间外的可行解；同时缺少价格 tick、涨跌停、最小交易单位和流动性约束。

**建议：** 对单调约束使用解析反解；非线性约束使用有边界的数值求解器，并输出约束余量和失败原因。搜索边界必须来自明确业务约束，不能使用没有业务含义的 50% 常数。

### P2-4：停牌、数据延迟、退市仍然部分依赖“目标日无 K 线”的启发式

报告已经承认缺少权威逐日停复牌源。当前 `unavailable` 的状态无法仅靠缺 K 线准确区分停牌、数据延迟和退市。

**建议：** 引入逐日证券状态数据；在没有权威状态时标记 `unknown_missing_bar`，不要直接把它解释为停牌或退市。后续标签兑现应支持数据补齐后的版本化重算。

### P2-5：Phase 1 尚未形成训练集构建的完整数据契约

现在有标签筛选原语，但缺少统一训练样本对象，无法确保后续每个模型都采用相同 PIT 规则。

**建议：** Phase 2 不允许各模型分别读取 SQLite 后自行过滤。必须统一通过一个 Training Dataset Builder，输出训练数据、样本排除原因、特征版本、标签版本、训练 cutoff 和数据快照引用。

---

## 5. 对最终交易目标的影响

当前系统距离“给出买卖价格和收益依据”还差以下关键环节：

| 用户最终需要知道 | 当前状态 | 必须补齐 |
|---|---|---|
| 哪个周期更值得持有 | 六周期历史标签已建立，但没有六周期独立训练模型 | Phase 2 六周期独立训练 + OOS 评估 |
| 买入价多少合适 | 只有数学纯函数，没有完整决策引擎；买入区间下沿定义有误 | 修复 P1-3，接入真实预测分布和交易规则 |
| 卖出价多少合适 | 有预测分位的基础，但未统一成可执行卖出情景 | P10/P50/P90 情景 + 目标达成概率 + 净收益 |
| 收益大概多少 | 当前还不能可靠输出交易净收益 | 买卖两侧成本、成交约束、仓位/股数 |
| 最大可能亏损 | 有波动率/止损数学原型，但没有完整持有路径风险和真实成交模拟 | MAE/MFE、跳空、停牌、跌停和滑点压力测试 |
| 依据是什么 | 有技术特征，但缺模型诊断、系数/SHAP、预测误差和可靠性解释 | Phase 3 诊断系统 |
| 预测是否真的有效 | 有部分预测评估，但缺完整策略净收益、Purge/Embargo | Phase 5 严格 OOS 策略回测 |

### 必须坚持的产品原则

最终界面不能只显示“模型预测上涨 5%”或“建议买入 100 元”。

每个周期都应该展示：

1. 当前价格和数据截止时间。
2. 预测持有周期及目标日期。
3. 悲观/正常/乐观目标价（P10/P50/P90）。
4. 对应的净收益率和净盈亏金额。
5. 合理买入区间和最高可接受买价。
6. 参考卖出目标价及其达成概率（只有概率校准通过后才能称为概率）。
7. MAE、持有期间风险、止损参考及跳空压力。
8. 采用的模型、模型权重、训练窗口、OOS 指标。
9. 特征贡献和关键依据。
10. 决策是否通过数据质量、样本数、校准、OOS 和交易可执行性门禁。

如果数据或验证不够，必须显示 N/A 和具体原因，不得强行给买卖价。

---

## 6. 推荐整改顺序

### Gate A：Phase 1 必修复（阻断 Phase 2）

1. 修复 P0-1：训练 cutoff 同时约束特征与标签可用时间。
2. 修复 P0-2：行情内容级 hash 和版本化快照。
3. 修复 P1-1：日历权威性与覆盖范围进入 Strict PIT。
4. 修复 P1-2：移除生产 API 可控的 `today` 成熟度参数。
5. 修复并补齐 D1–D10 真实时间边界测试。

### Gate B：买入决策数学修订

1. 修复 P1-3：买入区间下沿与止损参考价分离。
2. 修复 P1-4：交易成本与真实交易单位建模。
3. 修复 P1-5：输出悲观/正常/乐观净收益情景。
4. 补充价格 tick、涨跌停、停牌和成交约束。

### Gate C：进入 Phase 2

Phase 2 应实现：

- Ridge 作为可解释基准模型；
- LightGBM / XGBoost 按六个 horizon 独立训练；
- ARIMA 作为收益预测候选，需证明其 OOS 增益；
- GARCH/EGARCH 只负责条件波动风险；
- HMM 只负责市场状态识别；
- Ensemble 权重只允许由历史 OOS 表现确定；
- 每个模型保存训练 cutoff、训练窗口、特征版本、标签版本、数据版本和 OOS 指标；
- 统一从 Training Dataset Builder 读取 PIT 合格数据。

### Gate D：Phase 3–5

- Phase 3：统一预测分布、概率校准、模型诊断。
- Phase 4：买入决策引擎，计算买入区间、最高买价、目标卖价、净收益和风险。
- Phase 5：严格策略回测，计入交易成本、成交限制、Purge/Embargo、MAE/MFE、Sharpe、最大回撤等。

**不要把 Phase 4 提前到 Phase 2/3 之前。** 没有可靠的六周期预测分布和样本外验证，买入决策只能是公式演示，不能作为真实交易建议。

---

## 7. 本次审查的文件证据

以下链接均固定到本次审查的 commit：

- [label_engine.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/label_engine.py)
- [feature_snapshot.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/feature_snapshot.py)
- [pit_validation.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/pit_validation.py)
- [phase1_store.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/phase1_store.py)
- [phase1_api.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/phase1_api.py)
- [decision/formulas.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/decision/formulas.py)
- [trading_calendar.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/app/prediction/trading_calendar.py)
- [test_phase1_api.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/tests/test_phase1_api.py)
- [test_phase1_pit_validation.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/tests/test_phase1_pit_validation.py)
- [test_buy_decision_math.py](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/tests/test_buy_decision_math.py)
- [PHASE1_IMPLEMENTATION_REPORT.md](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/docs/PHASE1_IMPLEMENTATION_REPORT.md)
- [BUY_DECISION_ENGINE_SPEC.md](https://github.com/PengYanBen/quant/blob/366945a44a791eb7c642c9e14fbae2bb6c135b3c/docs/BUY_DECISION_ENGINE_SPEC.md)

---

## 8. 最终验收意见

**Phase 1：工程骨架基本完成；严格 PIT 可信性尚未通过审查。**

**Phase 2：暂缓正式训练。** 先修复 P0-1、P0-2 和 P1-1 至 P1-2，并重新运行历史时点泄漏测试。

这次最重要的不是增加更多模型，而是先确保模型训练时没有看到未来数据、预测分布能经得起样本外验证。否则模型越多，输出越丰富，也可能只是把错误的历史信息拟合得更漂亮。

系统的最终成功标准不是“预测页面显示很多模型结果”，而是：

> 对每只股票、每个持有周期，系统能够给出有证据的买入区间、最高可接受买价、目标卖出价、悲观/正常/乐观净收益、最大不利风险，并说明这些数字由哪些模型、哪些数据、哪些历史 OOS 表现支持；证据不足时明确 N/A。
